"""``asp harness sim`` and ``asp harness init`` for a study whose ``[harness] name`` is
``stream`` (``harness/cli.py`` hands over to these).

A points file is a JSON list of runs (``sim/run.py``)::

    [{"unit": "st_rle", "point": {"n": 4096, "mean_run": 4}, "source": "full",
      "consumer": "sink", "with_baseline": true},
     {"unit": "st_rle", "point": {"capture": "captures/l10", "spec": "spec.json",
      "limit": 2048}, "source": "random", "consumer": "check", "with_baseline": true}]

Harness parameters (``IN_W``, ``OUT_W``, ``CFG_W``): the harness defaults, then the study's
own ``model/config.py`` values for those names (a study fixes its widths where it fixes
everything else), then ``--set``. Paths in a point (``capture``, ``spec``) are relative to
the study root.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from agentsparse import study as _study
from agentsparse.harness.cli import with_sources
from agentsparse.study import build_root

from . import kernel
from .model import config

PATH_KNOBS = ("capture", "spec")


class StudyDefaults:
    """What a stream study supplies when the command line does not: its unit
    (``[harness] unit``, else the study top), the unit's sources (``hw/rtl/<unit>.sv`` plus
    ``[harness] sources``), its include directory, its job builder
    (``model/<unit>.py::job``) and its points (``harness_points.json``)."""

    def __init__(self, sd: Path | None) -> None:
        self.root = sd
        self.unit: str | None = None
        self.sources: list[str] = []
        self.includes: list[str] = []
        self.job_ref: str | None = None
        self.points: str | None = None
        if sd is None:
            return
        st = _study.load(sd)
        unit = str(st.harness.get("unit") or st.top)
        if (sd / "harness_points.json").is_file():
            self.points = str(sd / "harness_points.json")
        if (sd / "hw" / "rtl" / "gen").is_dir():
            self.includes = [str(sd / "hw" / "rtl" / "gen")]
        if unit in kernel.BUILTIN_UNITS:
            return
        self.unit = unit
        from agentsparse.flow.regress import unit_sources

        self.sources = [str(p) for p in unit_sources(sd, unit, st.harness.get("sources", []))]
        if (sd / "model" / f"{unit}.py").is_file():
            self.job_ref = f"{sd / 'model' / f'{unit}.py'}::job"

    def apply(self, pts: list[dict[str, Any]]) -> None:
        for spec in pts:
            if spec["unit"] == self.unit and self.job_ref and not spec.get("job_ref"):
                spec["job_ref"] = self.job_ref
            if self.root is None:
                continue
            point = spec.get("point", {})
            for key in PATH_KNOBS:
                if isinstance(point.get(key), str) and not Path(point[key]).is_absolute():
                    point[key] = str((self.root / point[key]).resolve())


def _relative(res: dict[str, Any], root: Path | None) -> None:
    """Records carry study-relative paths, never a machine path."""
    for key in PATH_KNOBS:
        val = res["point"].get(key)
        if root is not None and isinstance(val, str) and Path(val).is_absolute():
            try:
                res["point"][key] = str(Path(val).relative_to(root.resolve()))
            except ValueError:
                res["point"][key] = Path(val).name


def harness_overrides(root: Path | None, sets: dict[str, Any]) -> tuple[dict, dict]:
    """(harness overrides, study overrides) of one command: the study's config.py values
    for the harness's names, then ``--set`` (split as the memory-path harness does)."""
    study_names: set[str] = set()
    base: dict[str, Any] = {}
    if root is not None and (root / "model" / "config.py").is_file():
        from agentsparse.flow import params as flow_params

        values = flow_params.effective(root, {})
        study_names = set(flow_params.load_config(root).PARAMS)
        base = {k: values[k] for k in config.PARAMS if k in values}
    unknown = sorted(set(sets) - set(config.PARAMS) - study_names)
    if unknown:
        raise SystemExit(f"--set {unknown}: not a stream-harness parameter "
                         f"({', '.join(sorted(config.PARAMS))}) nor a study parameter")
    harness = {**base, **{k: v for k, v in sets.items() if k in config.PARAMS}}
    return harness, {k: v for k, v in sets.items() if k in study_names}


def summary(runs: list[dict[str, Any]]) -> str:
    rows = ["unit             role       source   consumer   bit_exact  in/cyc  out/cyc  "
            "latency  cycles  point"]
    for r in runs:
        t = r.get("traffic", {})
        rows.append(f"{r['unit']:<16} {r['role']:<10} {t.get('source', 'full'):<8} "
                    f"{t.get('consumer', 'sink'):<10} "
                    f"{(r['bit_exact'] and not r['protocol_violations'])!s:<10} "
                    f"{r['in_beats_per_cycle']:<7.3f} {r['out_beats_per_cycle']:<8.3f} "
                    f"{r['latency_cycles']:<8} {r['counters']['busy_cycles']:<7} "
                    f"{json.dumps(r['point'])}")
    from .records import pairs_caveat

    def counts(x: dict[str, Any]) -> dict[str, Any]:
        c = x["counters"]
        return {"in_beats": c.get("in_beats"), "out_beats": c.get("out_beats"),
                "cycles": c.get("busy_cycles")}

    # a baseline run follows its unit's: said once, over the pairs that are not like for like
    pairs = [(prev, r) for prev, r in zip(runs, runs[1:], strict=False)
             if r.get("paired") and prev.get("role") != "baseline"]
    note = pairs_caveat([(counts(c), counts(b)) for c, b in pairs],
                        "/".join(dict.fromkeys(c["unit"] for c, _ in pairs)),
                        "/".join(dict.fromkeys(b["unit"] for _, b in pairs)))
    if not note:
        return "\n".join(rows)
    return "\n".join(rows + [f"NOTE: {note}"])


def sim(args: argparse.Namespace, root: Path | None, labels: tuple[str | None, str | None],
        record_dir: Path | None) -> int:
    from agentsparse.harness import cli as hcli

    from . import records
    from .sim.run import simulate

    sdef = StudyDefaults(root)
    path = args.points or sdef.points or str(Path(__file__).parent / "example_points.json")
    pts = json.loads(Path(path).read_text())
    if isinstance(pts, list) and pts and all("st_unit" in p for p in pts):
        return kernel_sim(args, root, pts, sdef, labels, record_dir)
    if not isinstance(pts, list) or not all("unit" in p for p in pts):
        raise SystemExit("a points file is a JSON list of objects with a 'unit' (or, for the "
                         "stream kernel, an 'st_unit')")
    sdef.apply(pts)
    overrides, study_over = harness_overrides(root, _study.parse_sets(args.set))
    sb = hcli.sim_build_dir(args, root, "stream")
    build_dir = sb.run
    includes = list(sdef.includes)
    if study_over:
        hcli.study_point(root, study_over, build_dir / "study_gen")
        includes.insert(0, str(build_dir / "study_gen"))
    out = simulate(pts, overrides=overrides or None,
                   extra_sources=with_sources(sdef.sources, args.src),
                   include_dirs=includes, build_dir=build_dir)
    if out.get("ok") is None:
        print(f"skipped: {out.get('skipped')}")
        return 0
    runs = out["results"]
    for r in runs:
        _relative(r, root)
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        print(summary(runs))
        if not out["ok"]:
            from agentsparse.flow.regress import missing_module_hint

            print(out.get("log_tail") or "")
            print(missing_module_hint(out.get("log_tail") or ""))
    if record_dir is not None and runs:
        params = records.paired_params(runs, out["params"], study_over)
        for res, prm in zip(runs, params, strict=True):
            records.record_run(record_dir, res, prm, tier="sim_rtl", tools=out["tools"],
                               artifacts=[str(build_dir)], role=labels[0],
                               variant=labels[1])
        print(f"{len(runs)} records appended to {record_dir / 'results' / 'records.jsonl'}")
    hcli.finish_sim_build(sb, bool(out["ok"]))
    return 0 if out["ok"] else 1


def init(sd: Path, unit: str | None) -> int:
    from agentsparse.harness import cli as hcli

    from . import starter

    st = _study.load(sd)
    unit = unit or re.sub(r"[^a-z0-9_]", "_", st.name.lower())
    own = unit not in starter.BUILTIN_UNITS
    if own:
        hcli.drop_worked_example(sd, "stream")
    out = starter.init(sd, unit)
    for path in out["written"]:
        print(f"wrote {path}")
    for path in out["kept"]:
        print(f"kept  {path} (exists)")
    if own and hcli.top_to_unit(sd, unit):
        print(f"set [study] top = \"{unit}\" in study.toml")
    print(f"next: asp harness sim   (unit {unit} and the baseline st_passthrough)")
    return 0


# ── the stream kernel: points, simulation, asp deploy ───────────────────────────────────

KERNEL_UNITS = ["st_passthrough", "st_rle"]  # always in a stream bitstream (plus the study's)
KNOB_KEYS = ("frames", "source_pattern")


def kernel_points(pts: list[dict[str, Any]], sdef: StudyDefaults
                  ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Card points into (slot point, run settings) pairs, each ``with_baseline`` point
    followed by its baseline (the same input through the ``st_passthrough`` slot). A
    card point: ``{"st_unit", "point": {knobs}, "frames", "source_pattern", "mode",
    "throttle", "with_baseline"}``."""
    out = []
    for spec in pts:
        if "st_unit" not in spec:
            raise SystemExit("a stream kernel point names its unit as 'st_unit'")
        slot = {"st_unit": spec["st_unit"], **spec.get("point", {}),
                **{k: spec[k] for k in KNOB_KEYS if k in spec}}
        if spec["st_unit"] == sdef.unit and sdef.job_ref:
            slot.setdefault("st_job_ref", sdef.job_ref)
        run = {"mode": spec.get("mode", "sink"), "throttle": spec.get("throttle")}
        role = "baseline" if spec["st_unit"] == "st_passthrough" else "candidate"
        out.append((slot, {**run, "role": role}))
        if spec.get("with_baseline"):
            out.append(({**slot, "st_as_baseline": True},
                        {**run, "role": "baseline", "paired": True}))
    return out


def _kernel_units(args: argparse.Namespace, sdef: StudyDefaults) -> list[str]:
    extra = [sdef.unit] if sdef.unit else []
    return list(dict.fromkeys([*KERNEL_UNITS, *extra, *(getattr(args, "unit", None) or [])]))


def _split(root: Path | None, sets: list[str] | None) -> tuple[dict, dict]:
    """(stream overrides, memory-path overrides) of one stream-kernel command (``asp
    harness sim`` on card points, ``asp deploy build``). A study parameter is refused: the
    stream kernel is generated from the harness's parameters and the study's committed
    header only, so a ``--set`` of a study name would be dropped while the command went on
    (``--set K=8`` once built the same kernel)."""
    from agentsparse.harness.memory_path.model import config as mp_config

    parsed = _study.parse_sets(sets)
    mp = {k: v for k, v in parsed.items() if k in mp_config.PARAMS and k not in config.PARAMS}
    st, study_over = harness_overrides(root, {k: v for k, v in parsed.items() if k not in mp})
    if study_over:
        raise SystemExit(f"--set {sorted(study_over)}: study parameter(s); the stream kernel "
                         "(card points, asp deploy build) is generated at the study's "
                         "committed header and would not apply them. Commit the values in "
                         "model/config.py (asp regress --regen), or simulate the unit alone "
                         "(a points file of 'unit' entries) at the --set point")
    return st, mp


def kernel_sim(args: argparse.Namespace, root: Path | None, pts: list[dict[str, Any]],
               sdef: StudyDefaults, labels: tuple[str | None, str | None],
               record_dir: Path | None) -> int:
    """``asp harness sim`` on card points (``st_unit``): the stream kernel against the
    calibrated memory model, recorded at ``sim_rtl`` with the card's params."""
    from agentsparse.harness import cli as hcli

    from .sim.kernel_run import MP_KEYS, simulate_kernel

    st_over, mp_over = _split(root, args.set)
    hcli._memory_arg(args)  # --memory reaches the kernel's memory model (ASP_MP_MEMORY)
    pairs = kernel_points(pts, sdef)
    sim_pts = []
    for slot, run in pairs:
        sp = {**slot, "mode": run["mode"]}
        if run.get("throttle") is not None:
            sp["throttle"] = run["throttle"]
        sim_pts.append(sp)
    sb = hcli.sim_build_dir(args, root, "stream-kernel")
    build_dir = sb.run
    out = simulate_kernel(sim_pts, units=_kernel_units(args, sdef), overrides=st_over or None,
                          mp_overrides=mp_over or None,
                          extra_sources=with_sources(sdef.sources, args.src),
                          build_dir=build_dir)
    if out.get("ok") is None:
        print(f"skipped: {out.get('skipped')}")
        return 0
    runs = out.get("results", [])
    for res, (slot, run) in zip(runs, pairs, strict=False):
        res.update(role=run["role"], paired=run.get("paired", False))
        if run.get("throttle") is not None:
            res["throttle"] = run["throttle"]
        res["point"] = {k: v for k, v in slot.items() if k not in MP_KEYS}
    print(kernel_summary(runs))
    if not out["ok"]:
        print((out.get("verdict") or {}).get("log_tail") or "")
    if record_dir is not None and runs:
        _record_kernel(record_dir, runs, out["params"], out["mp_params"], "sim_rtl",
                       (out.get("verdict") or {}).get("tools", {}),
                       [str(build_dir / "results.json")], labels)
    hcli.finish_sim_build(sb, bool(out["ok"]))
    return 0 if out["ok"] else 1


def kernel_summary(runs: list[dict[str, Any]]) -> str:
    rows = ["unit            role       mode       frames pattern     bit_exact  port_eff  "
            "in/cyc  out/cyc  latency  cycles   point"]
    for r in runs:
        pt = r["point"]
        unit = "st_passthrough" if pt.get("st_as_baseline") else pt["st_unit"]
        knobs = {k: v for k, v in pt.items() if not k.startswith("st_") and k not in KNOB_KEYS}
        rows.append(f"{unit:<15} {r['role']:<10} {r['mode']:<10} {pt.get('frames', 1):<6} "
                    f"{pt.get('source_pattern', 0):#010x}  {r['bit_exact']!s:<10} "
                    f"{r['port_efficiency']:<9.3f} {r.get('st_in_beats_per_cycle', 0):<7.3f} "
                    f"{r.get('st_out_beats_per_cycle', 0):<8.3f} "
                    f"{r.get('st_latency_cycles', '-')!s:<8} "
                    f"{r['counters']['busy_cycles']:<8} {json.dumps(knobs)}")
    return "\n".join(rows)


def _record_kernel(sd: Path, runs: list[dict[str, Any]], st: dict[str, Any],
                   mp: dict[str, Any], tier: str, tools: dict[str, str],
                   artifacts: list[str], labels: tuple[str | None, str | None]) -> None:
    from . import records

    prev: dict[str, Any] | None = None
    for res in runs:
        params = records.kernel_params(res, st, mp)
        if res.get("paired") and prev is not None:
            params = dict(prev)
        records.kernel_run_record(sd, res, params, tier=tier,
                                  tools={**(res.get("card_tools") or {}), **tools},
                                  artifacts=artifacts, role=labels[0], variant=labels[1])
        prev = params
    print(f"{len(runs)} records appended to {sd / 'results' / 'records.jsonl'}")


def _deploy_dir(args: argparse.Namespace, root: Path | None) -> Path:
    if args.build_dir:
        return Path(args.build_dir).resolve()
    return (build_root(root) if root else Path.cwd() / "build") / "deploy" / kernel.KERNEL


def deploy_build(args: argparse.Namespace, root: Path | None) -> int:
    from agentsparse.harness.memory_path.fpga import build as mp_build

    from .fpga import build

    sdef = StudyDefaults(root)
    units = _kernel_units(args, sdef)
    st_over, mp_over = _split(root, args.set)
    bdir = _deploy_dir(args, root)
    from agentsparse.harness import cli as hcli

    prep = build.card_prepare(bdir, units=units, overrides=st_over or None,
                              mp_overrides=mp_over or None,
                              extra_sources=with_sources(sdef.sources, args.src),
                              bank=args.bank,
                              **hcli.build_identity(root, sdef.unit,
                                                    with_sources(sdef.sources, args.src)))
    print(f"stream kernel {prep['name']}: units {prep['units']} (UNIT_SEL = index), widths "
          f"IN_W={prep['stream_params']['IN_W']} OUT_W={prep['stream_params']['OUT_W']}, "
          f"HBM[{prep['bank']}]")
    pkg = mp_build.package_xo(prep)
    if not pkg.get("ok"):
        print(json.dumps(pkg, indent=1))
        return 0 if pkg.get("ok") is None else 1
    print(f"packaged {pkg['xo']} in {pkg['duration_s']} s")
    link = mp_build.start_link(prep, detach=not args.wait)
    print(json.dumps(link, indent=1, default=str))
    return 0 if link.get("ok") else 1


def deploy_run(args: argparse.Namespace, root: Path | None,
               labels: tuple[str | None, str | None], record_dir: Path | None) -> int:
    import os
    import shlex
    import sys

    from agentsparse.harness import cli as hcli
    from agentsparse.harness.memory_path.fpga import build as mp_build
    from agentsparse.hwtools import launch, xrt

    sdef = StudyDefaults(root)
    path = args.points or (str(root / "card_points.json") if root and
                           (root / "card_points.json").is_file() else None)
    if not path:
        raise SystemExit("asp deploy run (stream): --points FILE or card_points.json")
    pairs = kernel_points(json.loads(Path(path).read_text()), sdef)
    if args.xclbin:
        xclbin = Path(args.xclbin).resolve()
        if not xclbin.exists():
            raise SystemExit(f"no bitstream at {xclbin}")
    else:
        st0 = mp_build.status(_deploy_dir(args, root))
        xclbin = Path(st0["xclbin"])
        if not xclbin.exists():
            raise SystemExit(f"no bitstream at {xclbin} (state: {st0.get('state')})")
    # the build that made this bitstream, never another directory's (hcli.bitstream_build)
    bjson, info = hcli.bitstream_build(xclbin, args.build_dir)
    st = mp_build.status(xclbin.parent)
    missing = sorted({s["st_unit"] for s, _ in pairs} - set(info["stream_units"]))
    if missing:
        raise SystemExit(f"stream unit(s) {missing} are not in {xclbin} "
                         f"({info['stream_units']}): a new unit needs a new bitstream")
    setup = hcli._xrt_setup()
    if not setup:
        raise SystemExit("XRT setup script not found (site key xrt_setup or xbutil's tree)")
    clk = args.clk_mhz or st.get("achieved_mhz") or info["clk_mhz"]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(hcli.PACKAGE_ROOT), env.get("PYTHONPATH", "")])
    runs, failed = [], 0
    for slot, run in pairs:
        if run.get("paired"):
            continue  # the host runs the baseline right after its unit
        with_base = any(s.get("st_as_baseline") and {**s, "st_as_baseline": False} ==
                        {**slot, "st_as_baseline": False} for s, _ in pairs)
        cmd = [sys.executable, "-m", "agentsparse.harness.stream.host.run_point",
               "--xclbin", str(xclbin), "--build-json", str(bjson),
               "--card", str(args.card), "--point", json.dumps(slot), "--mode", run["mode"],
               "--clk-mhz", str(clk)]
        if run.get("throttle") is not None:
            cmd += ["--throttle", str(run["throttle"])]
        if with_base:
            cmd.append("--with-baseline")
        shell = f"source {shlex.quote(setup)} >/dev/null 2>&1; exec {shlex.join(cmd)}"
        if args.lock:  # with the workspace lock first, when the host has one
            shell = hcli.card_lock_shell(args.lock, shell, args.lock_timeout)
        proc = launch.shell(shell, env=env, timeout=args.timeout)
        result, why = xrt._parse_result_line(proc.stdout)
        if result is None:
            failed += 1
            print(f"point {slot}: {why or proc.why()}{hcli.card_lock_note(args, proc)}\n"
                  f"{(proc.output or proc.why())[-2000:]}")
            continue
        failed += not result["ok"]
        for r in result["runs"]:
            r["point"] = {k: v for k, v in r["point"].items() if k != "st_job_ref"}
            if run.get("throttle") is not None:
                r["throttle"] = run["throttle"]
            ran = "st_passthrough" if r["point"].get("st_as_baseline") else r["point"]["st_unit"]
            r["card_tools"] = hcli.card_tools(xclbin, result, info, root, ran, sdef.unit)
        runs.extend(result["runs"])
    if args.json:
        print(json.dumps(runs, indent=1, default=str))
    elif runs:
        print(kernel_summary(runs))
    if record_dir is not None and runs:
        tools = {"xrt": xrt.check().get("version") or "unknown", "clk_mhz": str(clk)}
        _record_kernel(record_dir, runs, info["stream_params"], info["params"], "fpga",
                       tools, [str(xclbin)], labels)
        bad = [r["card_tools"] for r in runs if r["card_tools"].get("identity_verified") != "true"]
        if bad:
            print(f"IDENTITY UNVERIFIED for {len(bad)} record(s): " + "; ".join(
                dict.fromkeys(str(t.get("identity_unverified")) for t in bad)))
    return 1 if failed else 0


def deploy_cost(args: argparse.Namespace, root: Path | None, record_dir: Path | None) -> int:
    from agentsparse.harness.memory_path.fpga import cost as mp_cost

    from .fpga import cost

    bdir = _deploy_dir(args, root)
    info = json.loads((bdir / "build.json").read_text())
    costs = mp_cost.measure(bdir, info, dcp=args.dcp, rerun=args.rerun)
    if not costs.get("ok"):
        print(json.dumps(costs, indent=1, default=str))
        return 0 if costs.get("ok") is None else 1
    deep = cost.slot_report(bdir, info, dcp=args.dcp, rerun=args.rerun)
    if not deep.get("ok"):
        print(json.dumps(deep, indent=1, default=str))
        return 0 if deep.get("ok") is None else 1
    slots = cost.slot_costs(Path(deep["report"]).read_text(errors="replace"), info["units"])
    print(cost.table(costs, slots))
    if record_dir is not None:
        recs = cost.record(record_dir, info, costs, slots)
        print(f"{len(recs)} records appended to {record_dir / 'results' / 'records.jsonl'}")
    return 0
