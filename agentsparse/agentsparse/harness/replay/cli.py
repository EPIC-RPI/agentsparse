"""``asp replay ...``: the replay harness from the command line.

Registered through ``register(subparsers)``; the integrator wires it into the harness
subcommands. Subcommands: ``cells`` (list and drift-check the library), ``characterize``
(error metrics of one cell), ``synthetic`` (write a synthetic capture), ``run`` (the whole
evidence chain for cells on a capture, with records), ``eval`` (the injector's fixed-point
accuracy of cells, with records), ``emu`` (netlist emulation of a cell and its
equivalence check, ``cells.emu``), ``table`` (the per-cell summary of a records file).

Inside a study whose ``[harness] name = "replay"``: ``--cell`` defaults to ``[harness] cell``
(sidecar path relative to the study root), ``--capture`` to ``[harness] capture``, the
baseline to ``[harness] baseline``; cell parameters come from the study's ``config.PARAMS``
with ``--set`` / ``ASP_PARAMS`` on top (and ``derive()``), one run per ``--grid`` point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# run.THROUGH, repeated so registering the CLI imports nothing heavy (a test ties the two).
THROUGH = ("model", "sim", "synth", "impl", "asic", "asic-route")
# model/config.py CORE_SETTABLE, repeated for the same reason (a test ties the two).
CORE_SETTABLE = ("LANES", "ACC_W", "ACT_AW", "WT_AW", "RES_AW")


def _cells(args: argparse.Namespace) -> int:
    """The library: one line per cell with the drift check; with ``--errors``,
    ``--records`` or ``--markdown`` the catalogue (``cells.catalogue``: every cell at its
    catalogue points with exhaustive error metrics, and the cell-alone FPGA cost read from
    records)."""
    import sys

    from agentsparse.harness import cells
    from agentsparse.harness.cells import catalogue

    bad = 0
    if not (args.errors or args.records or args.markdown):
        for name in cells.names():
            c = cells.load(name)
            problems = cells.check(c)
            bad += bool(problems)
            state = "ok" if not problems else "; ".join(problems)
            print(f"{name:14s} {c.op} {c.cls:11s} {c.w_a}x{c.w_b}->{c.w_y} "
                  f"latency {c.latency}  {state}")
        return 1 if bad else 0
    for name in cells.names():
        problems = cells.check(name)
        if problems:
            bad += 1
            print(f"{name}: drift check failed: {'; '.join(problems)}", file=sys.stderr)
    with_cost = not args.errors or bool(args.records)
    src = args.records or (str(catalogue.CATALOGUE_RECORDS) if with_cost else None)
    recs = catalogue.load_records(src) if src else []
    print(catalogue.table(catalogue.rows(recs), markdown=args.markdown, cost=with_cost))
    if with_cost:
        print(f"\ncost: cell-scope synth_fpga records of {src}", file=sys.stderr)
    return 1 if bad else 0


def _characterize(args: argparse.Namespace) -> int:
    """Uniform error metrics; with ``--capture`` also the capture check (``run.capture_check``
    on every captured row). Exit code 1 on overflow or a golden/capture disagreement; drift
    and gain are printed as warnings (exit 0) unless ``--strict`` or ``--tol`` is given; 2
    when the cell fails the drift check. Inside a study the cell takes its parameters from
    the study's effective ``config.PARAMS`` (``--set`` on top), as ``run`` and ``eval`` do;
    the output names them."""
    import sys

    from agentsparse.harness import cells

    st = _study()
    core, rest = split_core(points(argparse.Namespace(set=args.set, grid=None), st)[0])
    path = args.cell or _cells_arg(argparse.Namespace(cell=None), st)[0]
    problems = cells.check(cells.load(path))
    cell = cells.load(path, rest) if not problems else None
    problems = problems or cells.check(cell)
    if problems:
        print(f"{path}: drift check failed: {'; '.join(problems)}", file=sys.stderr)
        return 2
    rep: dict[str, Any] = cells.characterize(cell, samples=args.samples, seed=args.seed)
    bound = ", ".join(f"{k}={v}" for k, v in cell.point.items())
    source = ("the study's config.PARAMS, --set on top" if st is not None else "--set and "
              "the sidecar's defaults")
    chk = None
    if args.capture:
        from . import capture as cap
        from .model import config
        from .run import CHECK_TOL, base_of, capture_agreement, capture_check

        arrays, _ = cap.load(args.capture)
        spec = json.loads(Path(args.spec).read_text()) if args.spec else None
        chk = capture_check(cell, base_of(cell, _baseline_arg(st)), cap.quantize(arrays, spec),
                            config.params(core), rows=args.rows,
                            tol=CHECK_TOL if args.tol is None else args.tol,
                            strict=args.strict or args.tol is not None,
                            agreement=capture_agreement(arrays))
    code = 0 if chk is None or chk["ok"] else 1
    if args.json:
        print(json.dumps({**rep, "params": cell.point,
                          **({"capture": chk} if chk else {})}, indent=1))
        return code
    if bound:
        print(f"parameters of {cell.name}: {bound} (from {source})")
    skip = ("hazards", "warnings", "notes", "ok")
    for part in [rep] + ([{k: v for k, v in chk.items() if k not in skip}] if chk else []):
        print(" ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in part.items()))
    if chk is None:
        return 0
    for h in chk["hazards"]:
        print(f"HAZARD {h}")
    for wn in chk["warnings"]:
        print(f"WARNING {wn} (describes the cell; asp replay eval prices it)")
    where = "; ".join([args.capture, *chk["notes"]])
    print(f"capture check {'PASS' if code == 0 else 'FAIL'}"
          f"{' with warnings' if chk['warnings'] else ''} on {where}")
    return code


def _synthetic(args: argparse.Namespace) -> int:
    from . import capture

    path = capture.write_synthetic(args.dir, args.name, samples=args.samples, n_in=args.n_in,
                                   n_out=args.n_out, seed=args.seed)
    print(path)
    return 0


def _study() -> Any:
    from agentsparse import study as study_mod

    try:
        return study_mod.load()
    except study_mod.StudyError:
        return None


def points(args: argparse.Namespace, st: Any) -> list[dict[str, Any]]:
    """One parameter set per ``--grid`` point (a cross product), with ``--set`` fixed: in a
    study the effective ``config.PARAMS`` (``flow.params.effective``), else just the
    given values."""
    from agentsparse import study as study_mod
    from agentsparse.flow import sweep

    fixed = study_mod.parse_sets(args.set)
    grid = sweep.parse_grid(args.grid) if args.grid else {}
    pts = sweep.points(grid, fixed) if grid else [fixed]
    if st is None or not (st.root / "model" / "config.py").is_file():
        return pts
    from agentsparse.flow import params as flow_params

    # The replay core's own parameters (ACC_W, LANES, ...) are not the study's: a name the
    # study's config.py does not define goes to the core, the rest through the study.
    defined = set(flow_params.base(st.root))
    out = []
    for pt in pts:
        core = {k: v for k, v in pt.items() if k in CORE_SETTABLE and k not in defined}
        rest = {k: v for k, v in pt.items() if k not in core}
        out.append({**flow_params.effective(st.root, rest), **core})
    return out


def split_core(pt: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(core overrides, the rest)`` of one point: the replay core's settable parameters
    (``config.CORE_SETTABLE``: ``ACC_W``, ``LANES``, RAM sizes) shape the core around the
    cell; a study parameter of the same name reaches the core too."""
    core = {k: v for k, v in pt.items() if k in CORE_SETTABLE}
    return core, {k: v for k, v in pt.items() if k not in core}


def core_groups(pts: list[dict[str, Any]]) -> list[tuple[dict[str, Any],
                                                        list[dict[str, Any]]]]:
    """The points grouped by their core overrides (one core build per group), in order."""
    groups: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for pt in pts:
        core, rest = split_core(pt)
        key = json.dumps(core, sort_keys=True)
        groups.setdefault(key, (core, []))[1].append(rest)
    return list(groups.values())


def _cells_arg(args: argparse.Namespace, st: Any) -> list[str]:
    if args.cell:
        return [c for group in args.cell for c in group]
    if st is not None and st.harness.get("cell"):
        return [str(st.root / st.harness["cell"])]
    raise SystemExit("asp replay: no --cell (and no [harness] cell in study.toml)")


def _baseline_arg(st: Any) -> str | None:
    if st is None:
        return None
    b = str(st.harness.get("baseline") or "none")
    if b == "none":
        return None
    return str(st.root / b) if b.endswith(".toml") else b


def _run(args: argparse.Namespace) -> int:
    from . import report
    from .run import run

    st = _study()
    capture = args.capture or (str(st.root / st.harness["capture"])
                               if st is not None and st.harness.get("capture") else None)
    if not capture:
        print("asp replay run: no --capture (and no [harness] capture in study.toml)")
        return 2
    spec = json.loads(Path(args.spec).read_text()) if args.spec else None
    scopes = tuple(args.scope) if args.scope else ("cell", "datapath", "core")
    out: dict[str, Any] = {"cells": {}, "records": [], "ok": True}
    groups = core_groups(points(args, st))
    for core, pts in groups:  # one run per core build (ACC_W, LANES ...), baseline in each
        part = run(
            _cells_arg(args, st), capture, build_dir=args.build, study_dir=Path.cwd(),
            records_file=args.records, study=args.study, spec=spec, samples=args.samples,
            n=args.n, m=args.m, through=args.through, clk_mhz=args.clk_mhz,
            asic=not args.no_asic, only=args.only, asic_corner=args.asic_corner,
            points=pts, baseline_cell=_baseline_arg(st),
            scopes=scopes, overrides=core or None,
        )
        tag = "" if len(groups) == 1 else " [" + ", ".join(f"{k}={v}" for k, v in
                                                          sorted(core.items())) + "]"
        out["cells"].update({f"{k}{tag}": v for k, v in part["cells"].items()})
        out["records"] += part["records"]
        out["ok"] = out["ok"] and part["ok"]
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        print(report.table(out["records"]))
        for name, steps in out["cells"].items():
            for step, res in steps.items():
                if isinstance(res, dict) and res.get("ok") is None and "skipped" in res:
                    print(f"{name} {step}: skipped ({res['skipped']})")
                elif isinstance(res, dict) and res.get("ok") is False:
                    print(f"{name} {step}: FAILED {res.get('error', '')} "
                          f"{res.get('errors', '') or ''}")
    return 0 if out["ok"] else 1


def _eval(args: argparse.Namespace) -> int:
    from . import accuracy
    from .run import Recorder

    st = _study()
    h = st.harness if st is not None else {}
    model = args.model or h.get("eval_model")
    include = args.include or list(h.get("eval_include") or [])
    if not model or not include:
        print("asp replay eval: give -m MODEL and --include GLOB (or [harness] eval_model "
              "and eval_include in study.toml)")
        return 2
    quant = None
    spec_file = Path(args.spec) if args.spec else (st.root / "spec.json" if st else None)
    if spec_file is not None and spec_file.is_file():
        quant = json.loads(spec_file.read_text()).get("quant")
    layers = [x for group in args.layers for x in group.split(",")] if args.layers else None
    rec = Recorder(st.root if st is not None else None,
                   Path(args.records).resolve() if args.records else None, args.study)
    extra = injector_options(args)
    pts = points(args, st)
    common = dict(
        model=model, task=args.task or h.get("eval_task", "wikitext"),
        limit=args.limit or int(h.get("eval_limit", 8)),
        max_length=args.max_length or int(h.get("eval_max_length", 2048)),
        include=include, out_dir=Path(args.out).resolve(), quant=quant,
        baseline_cell=_baseline_arg(st), dry_run=args.dry_run, extra=extra)
    if args.unit:
        if layers:
            print("asp replay eval --unit: the unit runs on every included target; narrow "
                  "--include (for example --include '*layers.10.mlp.down_proj') instead of "
                  "--layers")
            return 2
        cand = [c for group in args.cell for c in group] if args.cell else (
            [str(st.root / st.harness["cell"])] if st is not None and st.harness.get("cell")
            else [])
        out = accuracy.evaluate_unit(
            rec, args.unit, pts, cells_=cand, study_root=st.root if st is not None else None,
            check_rows=args.check_rows, **common)
        if args.json:
            print(json.dumps(out, indent=1, default=str))
        return 0 if out["ok"] else 1
    core = sorted({k for pt in pts for k in split_core(pt)[0]})
    if core:
        print(f"asp replay eval: {', '.join(core)} shape the replay core's accumulation, "
              "but the injector's cell path accumulates exactly, so these runs would carry "
              "a parameter they ignore. Run the core's golden model in the loop instead: "
              "--unit agentsparse.harness.replay.model.replay:matvec")
        return 2
    out = accuracy.evaluate(
        rec, _cells_arg(args, st), pts, layers=layers, layer_glob=args.layer_glob, **common)
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    return 0 if out["ok"] else 1


def _emu(args: argparse.Namespace) -> int:
    """Netlist, manifest and equivalence check of each cell at each point (cells.emu)."""
    from agentsparse.harness.cells import emu

    from .run import Recorder

    st = _study()
    rec = Recorder(st.root if st is not None else None,
                   Path(args.records).resolve() if args.records else None, args.study)
    out: list[dict[str, Any]] = []
    ok = True
    from agentsparse.harness import cells

    seen: set[tuple[str, str]] = set()
    for ref in _cells_arg(args, st):
        for pt in points(args, st):
            c = cells.load(ref, pt)
            if (str(c.meta_path), c.label) in seen:  # a grid axis the cell does not take
                continue
            seen.add((str(c.meta_path), c.label))
            try:
                res = emu.prepare(c, Path(args.out).resolve(), rec, samples=args.samples,
                                  seed=args.seed, force=args.force)
            except emu.EmuError as exc:
                print(f"asp replay emu: {c.label}: {exc}")
                ok = False
                continue
            ok = ok and bool(res.get("ok"))
            out.append({"cell": c.label, "ok": res.get("ok"), "manifest": res.get("manifest"),
                        "record": (res.get("record") or {}).get("id"),
                        "reused": res.get("reused"), "mismatches": res.get("mismatches")})
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    return 0 if ok else 1


def injector_options(args: argparse.Namespace) -> list[str]:
    """The injector options ``asp replay eval`` forwards (docs/STREAMING.md of the
    injector): ``--cell-mode``, ``--check-rows``, ``--stream-stats``."""
    out: list[str] = []
    if getattr(args, "cell_mode", None):
        out += ["--cell-mode", args.cell_mode]
    if getattr(args, "check_rows", None) is not None:
        out += ["--check-rows", str(args.check_rows)]
    if getattr(args, "stream_stats", False):
        out.append("--stream-stats")
    return out


def _table(args: argparse.Namespace) -> int:
    from agentsparse import results

    from . import report

    print(report.table(results.load(args.records)))
    return 0


def _cell_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("--cell", action="append", nargs="+", metavar="CELL",
                   help="library cell names or sidecar paths (repeatable; default: "
                   "[harness] cell); the baseline runs once")
    q.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="a parameter of every run (cell parameters by name)")
    q.add_argument("--grid", action="append", metavar="NAME=V1,V2,...",
                   help="one parameter axis; repeat for a cross product")


def register(subparsers: Any) -> None:
    p = subparsers.add_parser("replay", help="replay harness: arithmetic cells on captures")
    sub = p.add_subparsers(dest="replay_command", metavar="<replay command>", required=True)

    q = sub.add_parser("cells", help="list the cell library and run the drift check; the "
                       "catalogue with --errors / --records / --markdown")
    q.add_argument("--errors", action="store_true",
                   help="the catalogue's error metrics (exhaustive at 8x8), no cost columns "
                   "unless --records is given")
    q.add_argument("--records", metavar="FILE",
                   help="records file or study directory with cell-scope synth_fpga records "
                   "for the cost columns (default: the library's catalogue.jsonl)")
    q.add_argument("--markdown", action="store_true", help="a Markdown table")
    q.set_defaults(func=_cells)

    q = sub.add_parser("characterize", help="error metrics of one cell (exhaustive at 8x8); "
                       "with --capture the check on whole captured rows: exit code 1 on "
                       "overflow or golden/capture disagreement, drift and gain as warnings")
    q.add_argument("cell", nargs="?", help="library cell name or path of a cell sidecar "
                   "(.toml); default: [harness] cell")
    q.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="a cell parameter, or a core parameter such as ACC_W")
    q.add_argument("--capture", help="<name>.npz, <name>.capture.json or stem: run the check")
    q.add_argument("--spec", help="shared specification (spec.json): quant section used")
    q.add_argument("--rows", type=int, help="check only the first N activation rows "
                   "(default: every row; the verdict line says when rows are cut)")
    q.add_argument("--tol", type=float, help="largest |dot_bias_rel| and |dot_gain_rel| "
                   "(default run.CHECK_TOL, 0.01); given, drift and gain fail the check")
    q.add_argument("--strict", action="store_true",
                   help="drift and gain beyond the tolerance fail the check (exit code 1)")
    q.add_argument("--samples", type=int, default=1 << 20, help="pairs when above 8x8")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_characterize)

    q = sub.add_parser("synthetic", help="write a synthetic capture (bridge format)")
    q.add_argument("dir")
    q.add_argument("--name", default="synthetic")
    q.add_argument("--samples", type=int, default=8)
    q.add_argument("--n-in", type=int, default=256)
    q.add_argument("--n-out", type=int, default=64)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(func=_synthetic)

    q = sub.add_parser("run", help="function and cost of cells on a capture, with records")
    _cell_args(q)
    q.add_argument("--capture", help="<name>.npz, <name>.capture.json or stem "
                   "(default: [harness] capture)")
    q.add_argument("--build", default="build/replay", help="build directory")
    q.add_argument("--records", help="records file when not inside a study")
    q.add_argument("--study", default="replay-library", help="study name outside a study")
    q.add_argument("--spec", help="shared specification (spec.json): quant section used")
    q.add_argument("--samples", type=int, default=8, help="activation rows replayed")
    q.add_argument("--n", type=int, default=256, help="input features replayed")
    q.add_argument("--m", type=int, default=64, help="weight rows replayed")
    q.add_argument("--through", default="synth", choices=THROUGH,
                   help="last step; the steps are cumulative: model, sim, synth (Vivado), "
                   "impl (+ Vivado place and route), asic (+ ASAP7 pre-layout, so Vivado "
                   "place and route runs too), asic-route (+ OpenROAD post-route); "
                   "--only runs one cost step alone")
    q.add_argument("--scope", action="append", choices=("cell", "datapath", "core"),
                   help="cost scopes (repeat; default all three)")
    q.add_argument("--clk-mhz", type=float, default=300)
    q.add_argument("--no-asic", action="store_true", help="skip both ASAP7 steps")
    q.add_argument("--only", choices=THROUGH[2:],
                   help="run this one cost step and nothing else (no function steps, no "
                   "other cost step; replaces --through): --only asic is the ASAP7 "
                   "pre-layout step alone, --only asic-route OpenROAD alone, --only impl "
                   "one Vivado run (synthesis and place and route records)")
    q.add_argument("--asic-corner", default=None, choices=("tt", "ss", "ff"),
                   help="ASAP7 corner that maps, gives the area and times the pre-layout "
                   "step, and routes the post-route step (default: tt, "
                   "asic.platform.DEFAULT_CORNER)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_run)

    q = sub.add_parser("eval", help="fixed-point accuracy of cells through the injector, "
                       "with records")
    _cell_args(q)
    q.add_argument("-m", "--model", help="model id (default: [harness] eval_model)")
    q.add_argument("-t", "--task", help="task (default: [harness] eval_task or wikitext)")
    q.add_argument("--limit", type=int, help="documents (default 8)")
    q.add_argument("--max-length", type=int, help="window tokens (default 2048)")
    q.add_argument("--include", action="append", metavar="GLOB",
                   help="targets on the fixed-point path (default: [harness] eval_include)")
    q.add_argument("--layers", action="append", metavar="L[,L...]",
                   help="put the cell only on these layers (default: every included "
                   "target; the fast cell path makes all layers the norm for 8-bit cells)")
    q.add_argument("--layer-glob", default="*layers.{L}.*",
                   help="cell-target glob of one layer (default '*layers.{L}.*')")
    q.add_argument("--spec", help="shared specification whose quant is used "
                   "(default: the study's spec.json, else int8 per row)")
    q.add_argument("--out", default="build/eval", help="result documents and specs")
    q.add_argument("--records", help="records file when not inside a study")
    q.add_argument("--study", default="replay-library", help="study name outside a study")
    q.add_argument("--unit", metavar="MODULE:FUNCTION",
                   help="run this golden model of the whole unit in the forward pass "
                   "(injector policy unit_model), e.g. "
                   "agentsparse.harness.replay.model.replay:matvec (the replay core, its "
                   "ACC_W and LANES from --set/--grid, the cell from --cell)")
    q.add_argument("--cell-mode", choices=("auto", "table", "gather", "direct", "correction",
                                           "bitslice"),
                   help="injector cell execution (default: the injector's, auto)")
    q.add_argument("--check-rows", type=int, metavar="N",
                   help="rows per call checked against the NumPy twin or golden model "
                   "(injector default 2; 0 disables)")
    q.add_argument("--stream-stats", action="store_true",
                   help="injector streaming statistics: <label>.stream.json is cited by "
                   "the record and its sizing figures recorded (acc_bits, ...)")
    q.add_argument("--dry-run", action="store_true", help="print the commands only")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_eval)

    q = sub.add_parser("emu", help="netlist emulation of cells: synthesize to gates, write "
                       "the manifest, check the generated evaluation against twin and RTL")
    _cell_args(q)
    q.add_argument("--out", default="build/emu", help="netlists, manifests, check runs")
    q.add_argument("--samples", type=int, default=1 << 20,
                   help="random pairs above 20 operand bits (plus every corner pair)")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--force", action="store_true", help="regenerate and re-check")
    q.add_argument("--records", help="records file when not inside a study")
    q.add_argument("--study", default="replay-library", help="study name outside a study")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_emu)

    q = sub.add_parser("table", help="per-cell summary of a records file")
    q.add_argument("records", help="records.jsonl or a study directory")
    q.set_defaults(func=_table)
