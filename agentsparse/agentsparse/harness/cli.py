"""``asp harness sim`` and ``asp deploy build|status|run|cost``: the memory-path harness
from the command line (docs/contracts/harness.md, study.md).

A points file is a JSON list of runs, the same for simulation and the card::

    [{"unit": "mp_index_gather", "point": {"pattern": "scattered", "n": 4096},
      "mode": "sink", "with_baseline": true},
     {"unit": "mp_passthrough", "point": {"beats": 65536}, "mode": "drain"}]

``unit`` is a unit top in the kernel, ``point`` its knobs (read by the unit's ``job``
function: built in for the harness's own units, ``job_ref`` for a study's), ``mode`` one of
sink / drain / throttled, ``with_baseline`` also runs the pass-through baseline at the same
output volume and records it with the same params. Records go to the study at ``-C`` /
the current directory (``results/records.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, NamedTuple

from agentsparse import study as _study
from agentsparse.hwtools import launch, slots
from agentsparse.study import build_root

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
DEFAULT_POINTS = HERE / "memory_path" / "example" / "points_sim.json"


def _points(path: str | None) -> list[dict[str, Any]]:
    pts = json.loads(Path(path or DEFAULT_POINTS).read_text())
    if not isinstance(pts, list) or not all("unit" in p for p in pts):
        raise SystemExit("a points file is a JSON list of objects with a 'unit'")
    return pts


def _study_dir(required: bool) -> Path | None:
    try:
        return _study.find_root()
    except _study.StudyError:
        if required:
            raise SystemExit("no study.toml here: run from a study root, use -C, or pass "
                             "--no-record") from None
        return None


def resolve_ref(ref: str | None, root: Path | None) -> str | None:
    """A ``"file.py::function"`` reference with a relative file made absolute against the
    study root (the simulation runs in its build directory, the card host in its own
    process); module references (``package.module::function``) are kept."""
    if not ref or root is None:
        return ref
    target, sep, func = ref.partition("::")
    if target.endswith(".py") and not Path(target).is_absolute():
        target = str((root / target).resolve())
    return target + sep + func


def with_sources(defaults: list[str], given: list[str] | None) -> list[str]:
    """The unit's sources and the files ``--src`` adds, in that order, each once: one
    rule for memory-path, stream and mem-ctrl (docs/contracts/study.md; the operator
    harness ignores ``--src``). A given file is used for the modules
    it defines, as a ``[harness] sources`` file is: the ``<m>.sv`` default of such a module
    is left out (a variant of a submodule replaces it instead of defining it twice)."""
    from agentsparse.flow.regress import _COMMENT, _MODULE_DEF

    extra = list(dict.fromkeys(given or []))
    defined = {m for g in extra if Path(g).is_file()
               for m in _MODULE_DEF.findall(_COMMENT.sub(" ", Path(g).read_text(
                   errors="replace")))}
    keep = [d for d in defaults if d in extra or Path(d).stem not in defined]
    return list(dict.fromkeys([*keep, *extra]))


class StudyDefaults:
    """What a memory-path study supplies when the command line does not: its unit
    (``[harness] unit``, else the study top), the unit's sources (``hw/rtl/<unit>.sv`` plus
    ``[harness] sources``), its include directory (``hw/rtl/gen``), its job builder
    (``model/<unit>.py::job``), its points (``harness_points.json``) and its baseline job
    (``[harness] baseline_job = "model/<file>.py::<function>"``, for the unit's points)."""

    def __init__(self, sd: Path | None) -> None:
        self.root = sd
        self.unit: str | None = None
        self.study_unit: str | None = None
        self.sources: list[str] = []
        self.includes: list[str] = []
        self.job_ref: str | None = None
        self.baseline_ref: str | None = None
        self.points: str | None = None
        if sd is None:
            return
        st = _study.load(sd)
        if st.harness.get("name") != "memory-path":
            return
        from .memory_path import kernel

        unit = str(st.harness.get("unit") or st.top)
        self.study_unit = unit
        ref = st.harness.get("baseline_job")
        if ref:
            if "::" not in str(ref) or not str(ref).split("::")[0].endswith(".py"):
                raise SystemExit(f"[harness] baseline_job = {ref!r}: expected "
                                 '"model/<file>.py::<function>" (relative to the study root)')
            self.baseline_ref = resolve_ref(str(ref), sd)
            if not Path(self.baseline_ref.split("::")[0]).is_file():
                raise SystemExit(f"[harness] baseline_job: no file {ref.split('::')[0]} "
                                 f"under {sd}")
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

    def apply(self, args: argparse.Namespace, pts: list[dict[str, Any]] | None = None) -> None:
        if self.unit and not getattr(args, "unit", None):
            args.unit = [self.unit]
        # --src adds to the unit's sources, never replaces them (one rule with stream and
        # mem-ctrl, docs/harnesses.md): before 2026-11-25 it replaced them here
        args.src = with_sources(self.sources, getattr(args, "src", None))
        for spec in pts or []:
            if spec["unit"] == self.unit and self.job_ref and not spec.get("job_ref"):
                spec["job_ref"] = self.job_ref
            if (spec["unit"] == self.study_unit and self.baseline_ref
                    and "baseline_ref" not in spec):
                spec["baseline_ref"] = self.baseline_ref
            for key in ("job_ref", "baseline_ref"):
                if spec.get(key):
                    spec[key] = resolve_ref(spec[key], self.root)


def _units(args: argparse.Namespace, pts: list[dict[str, Any]]) -> list[str]:
    from .memory_path import kernel

    return list(dict.fromkeys([kernel.BASELINE, *(args.unit or []),
                               *(p["unit"] for p in pts)]))


def _summary(runs: list[dict[str, Any]]) -> str:
    rows = ["unit              role       mode       bit_exact  port_eff  beats/req  "
            "requests  busy_cycles  point"]
    for r in runs:
        rows.append(f"{r['unit']:<17} {r['role']:<10} {r['mode']:<10} {r['bit_exact']!s:<10} "
                    f"{r['port_efficiency']:<9.3f} {r['beats_per_request']:<10.2f} "
                    f"{r['counters']['requests']:<9} {r['counters']['busy_cycles']:<12} "
                    f"{json.dumps(r['point'])}")
    return "\n".join(rows)


def _labels(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """The explicit ``(role, variant)`` of this command: ``--role`` / ``--variant``, else
    ``ASP_ROLE`` / ``ASP_VARIANT``; ``None`` where none is given, so the harness's own
    roles stand (``memory_path.records.labels_for``)."""
    from agentsparse.flow.records import ENV_ROLE, LabelError, apply_label_args, labels

    apply_label_args(args)
    try:
        role, variant = labels()
    except LabelError as exc:
        raise SystemExit(str(exc)) from None
    return (role if os.environ.get(ENV_ROLE, "").strip() else None), variant


def _record(sd: Path, runs: list[dict[str, Any]], p: dict[str, Any], tier: str,
            tools: dict[str, str], pts: list[dict[str, Any]], artifacts: list[str],
            estimate: bool, labels: tuple[str | None, str | None] = (None, None),
            study_params: dict[str, Any] | None = None) -> int:
    """Append the records of ``runs``; a run's own ``card_tools`` (the identity of what ran
    on the card for that point, :func:`card_tools`) go under ``tools`` (whose ``clk_mhz``,
    the clock the run used, is kept)."""
    from .memory_path import records
    from .memory_path.host import protocol

    params = records.paired_params(runs, p, study_params)
    n = 0
    for res, prm in zip(runs, params, strict=True):
        records.record_run(sd, res, prm, p, tier=tier,
                           tools={**(res.get("card_tools") or {}), **tools},
                           artifacts=artifacts, role=labels[0], variant=labels[1])
        n += 1
    if estimate:
        k = 0
        for spec in pts:
            job = protocol.build_job(spec["unit"], spec.get("point", {}), p,
                                     spec.get("job_ref"))
            jobs = [job] + ([protocol.baseline_job(job, p, ref=spec.get("baseline_ref"))]
                            if spec.get("with_baseline") else [])
            for j in jobs:
                n += records.record_estimate(sd, j, runs[k], params[k], p, role=labels[0],
                                             variant=labels[1]) is not None
                k += 1
    return n


# ── asp harness sim ─────────────────────────────────────────────────────────────────────


def split_sets(pairs: list[str] | None, sd: Path | None
               ) -> tuple[dict[str, Any], dict[str, Any]]:
    """``--set`` values split into (harness parameters, study parameters): a name the
    harness defines (``memory_path/model/config.py``) goes to the harness, a name the
    study's ``model/config.py`` defines to the study (both, when both define it); any other
    name is an error."""
    from .memory_path.model import config

    sets = _study.parse_sets(pairs)
    study_names: set[str] = set()
    if sd is not None and (sd / "model" / "config.py").is_file() and sets:
        from agentsparse.flow import params as flow_params

        study_names = set(flow_params.load_config(sd).PARAMS)
    unknown = sorted(set(sets) - set(config.PARAMS) - study_names)
    if unknown:
        raise SystemExit(
            f"--set {unknown}: not a harness parameter ({', '.join(sorted(config.PARAMS))})"
            + (f" nor a study parameter (model/config.py: {', '.join(sorted(study_names))})"
               if study_names else " (and no study model/config.py here)"))
    return ({k: v for k, v in sets.items() if k in config.PARAMS},
            {k: v for k, v in sets.items() if k in study_names})


def study_point(sd: Path | None, overrides: dict[str, Any], gen_dir: Path
                ) -> dict[str, Any]:
    """Apply study-parameter overrides for one harness run: the effective values (an error
    if config.py does not take them), the study's header rendered for them into
    ``gen_dir`` (first on the include path, ahead of the committed ``hw/rtl/gen``), and
    ``ASP_PARAMS`` set so the unit's job builder and the simulation see the same values."""
    if not overrides or sd is None:
        return {}
    from agentsparse.flow import params as flow_params

    st = _study.load(sd)
    try:
        values = flow_params.effective(sd, overrides)
    except flow_params.ParamError as exc:
        raise SystemExit(str(exc)) from None
    header = flow_params.HEADER.get(st.flavor)
    if header is not None:
        flow_params.write_header(gen_dir / header.name, flow_params.render(
            st.flavor, values, point=flow_params.point_name(overrides),
            hidden=flow_params.per_call(sd, values) if st.flavor == "hls" else ()))
    os.environ[flow_params.ENV] = json.dumps(values)
    return values


class SimBuild(NamedTuple):
    """Where one ``asp harness sim`` run builds: ``run``, this run's own directory (the
    compiled model and the files its records cite: spec, results, generated top and
    headers); ``temp``: a temporary directory outside a study, removed when the run
    passed (:func:`finish_sim_build`)."""

    run: Path
    temp: bool


SIM_PREFIX = "harness-"  # build/sim/harness-<name>: never regress's build/sim/<module>
COMPILED = "sim_build_*"  # what a passed run leaves no copy of (lib/cocotb_run.py)


def sim_build_dir(args: argparse.Namespace, root: Path | None, harness: str) -> SimBuild:
    """Where ``asp harness sim`` builds (found in review):
    ``--build-dir`` (everything there, as given); else, in a study, a directory of its own
    for this run, ``sim/harness-<harness>/runs/<time>-<pid>-<hex>`` under the study's
    build directory (``study.build_root``: ``[build] dir``, else ``$ASP_BUILD_DIR``, else
    ``<study>/build``), so two runs at once never write each other's files; else a
    temporary directory. Never a new directory under the system's temporary directory per
    run in a study. Each run compiles its own model there, as the temporary directory
    did; :func:`finish_sim_build` removes it when the run passed."""
    import os
    import secrets
    import tempfile
    from datetime import datetime

    if getattr(args, "build_dir", None):
        return SimBuild(Path(args.build_dir).resolve(), False)
    if root is not None:
        base = (build_root(root) / "sim" / f"{SIM_PREFIX}{harness}").resolve()
        run = base / "runs" / (f"{datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}-"
                               f"{secrets.token_hex(3)}")
        run.mkdir(parents=True)
        return SimBuild(run, False)
    tmp = tempfile.mkdtemp(prefix=f"asp_{harness.replace('-', '_')}_sim_")
    return SimBuild(Path(tmp).resolve(), True)


def finish_sim_build(build: SimBuild, ok: bool) -> None:
    """After a run: when it passed, a temporary directory is removed whole, and in a
    study the run directory loses its compiled models (``sim_build_*``, hundreds of MB for
    a controller) and keeps the small files its records cite; when it failed, everything
    is kept to look at. A ``--build-dir`` the caller gave is left as it is."""
    import shutil

    if not ok:
        return
    if build.temp:
        shutil.rmtree(build.run, ignore_errors=True)
        return
    if build.run.parent.name == "runs" and build.run.parent.parent.name.startswith(
            SIM_PREFIX):
        for d in sorted(build.run.rglob(COMPILED)):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def _memory_arg(args: argparse.Namespace) -> str:
    """The simulation memory preset: ``--memory``, else ``ASP_MP_MEMORY``, else the
    default; set in the environment, which the simulation process reads."""
    from agentsparse.hwtools.sim import AxiReadMemory

    from .memory_path.records import DEFAULT_MEMORY
    from .memory_path.sim.memory import MEMORY_ENV

    name = getattr(args, "memory", None) or os.environ.get(MEMORY_ENV) or DEFAULT_MEMORY
    if name not in AxiReadMemory.PRESETS:
        raise SystemExit(f"--memory {name!r}: one of {sorted(AxiReadMemory.PRESETS)}")
    os.environ[MEMORY_ENV] = name
    return name


def _sim(args: argparse.Namespace) -> int:
    from .memory_path.host import protocol
    from .memory_path.model import config
    from .memory_path.sim.memory import bank_warnings
    from .memory_path.sim.run import simulate

    root = _study_dir(False)
    if root is not None and _study.load(root).harness.get("name") == "stream":
        from .stream import cli as stream_cli

        return stream_cli.sim(args, root, _labels(args),
                              None if args.no_record else _study_dir(True))
    if root is not None and _study.load(root).harness.get("name") == "operator":
        from .operator import cli as op_cli

        _memory_arg(args)  # --memory reaches the kernel's and the unit memory models
        return op_cli.sim(args, root, _labels(args),
                          None if args.no_record else _study_dir(True))
    if root is not None and _study.load(root).harness.get("name") == "mem-ctrl":
        from .mem_ctrl import cli as mem_ctrl_cli  # the model controller's own sim

        return mem_ctrl_cli.sim(args, root)
    sdef = StudyDefaults(root)
    pts = _points(args.points or sdef.points)
    sdef.apply(args, pts)
    labels = _labels(args)
    sd = None if args.no_record else _study_dir(True)
    overrides, study_over = split_sets(args.set, root)
    preset = _memory_arg(args)
    sb = sim_build_dir(args, root, "memory-path")
    build_dir = sb.run
    includes = list(sdef.includes)
    if study_over:
        study_point(root, study_over, build_dir / "study_gen")
        includes.insert(0, str(build_dir / "study_gen"))
    p = config.params(overrides or None)
    for spec in pts:
        job = protocol.build_job(spec["unit"], spec.get("point", {}), p, spec.get("job_ref"))
        for line in bank_warnings(job, p, preset):
            print(f"warning: {spec['unit']} {json.dumps(job.point)}: {line}")
    out = simulate(pts, units=_units(args, pts), overrides=overrides or None,
                   extra_sources=args.src or [], include_dirs=includes,
                   build_dir=build_dir)
    if out.get("ok") is None:
        print(f"skipped: {out.get('skipped')}")
        return 0
    runs = out.get("results", [])
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        print(_summary(runs))
        if not out["ok"]:
            from agentsparse.flow.regress import missing_module_hint

            tail = out["verdict"].get("log_tail", out["verdict"].get("error", ""))
            print(tail)
            print(missing_module_hint(str(tail or "")))
    if sd is not None and runs:
        n = _record(sd, runs, out["params"], "sim_rtl", out["verdict"].get("tools", {}),
                    pts, [str(Path(out.get("build_dir") or build_dir) / "results.json")],
                    args.estimate,
                    labels, study_over)
        print(f"{n} records appended to {sd / 'results' / 'records.jsonl'}")
    finish_sim_build(sb, bool(out["ok"]))
    return 0 if out["ok"] else 1


# ── asp deploy ──────────────────────────────────────────────────────────────────────────


def _build_dir(args: argparse.Namespace) -> Path:
    if args.build_dir:
        return Path(args.build_dir).resolve()
    root = _study_dir(False) or Path.cwd()
    return build_root(root) / "deploy" / args.name


def _harness_name(root: Path | None) -> str | None:
    return _study.load(root).harness.get("name") if root is not None else None


def _stream_root() -> Path | None:
    """The study root when its harness is the stream harness (asp deploy hands over)."""
    root = _study_dir(False)
    if root is not None and _study.load(root).harness.get("name") == "stream":
        return root
    return None


def kernel_units(st: _study.Study, args: argparse.Namespace) -> list[str]:
    """The study units the kernel ``asp deploy build`` makes holds: ``--unit``, else (the
    operator harness, as ``operator.cli.prepare_kernel`` chooses) every unit of a study that
    lists ``[study] units``, else ``[harness] unit``; another harness: the study's top."""
    if getattr(args, "unit", None):
        return list(args.unit)
    if st.harness.get("name") != "operator":
        return [st.top]
    from .operator import composite

    if composite.declared(st).get("units"):  # [harness.kernel]: units of several studies
        return composite.refs(st, st.root)
    if (st.raw.get("study") or {}).get("units"):
        from .operator import units as op_units

        return list(op_units.study_units(st))
    return [st.harness["unit"]] if st.harness.get("unit") else []


def fit_gate(root: Path | None, args: argparse.Namespace) -> str:
    """Why ``asp deploy build`` should not link yet (``""``: go ahead): a unit IN THE
    KERNEL (:func:`kernel_units`) above ``fit.FIT_LUT_THRESHOLD`` LUT with no ``asp fit``
    record with a verdict, at the point being built, of a kernel that held it (what the
    calibration's large links did: ``fit.large_links_note``). A large study unit the kernel
    leaves out
    does not stop it. ``--no-fit-check`` overrides. Only where ``asp fit`` can build the
    kernel (``fit.FIT_HARNESSES``) does the refusal send the study to it; elsewhere it
    says that no fit record can be made and that ``--no-fit-check`` links anyway."""
    if root is None or getattr(args, "no_fit_check", False) \
            or getattr(args, "package_only", False):
        return ""
    from agentsparse.flow import fit

    from .operator import kernel as op_kernel

    try:
        st = _study.load(root)
        names = kernel_units(st, args)
    except _study.StudyError:
        return ""
    harness = st.harness.get("name") or "none"
    if harness not in fit.FIT_HARNESSES:  # the same refusal; asp fit cannot lift it here
        for name in names:
            s = fit.status(root, name)
            if s["large"] and s["fit"] is None:
                return (f"{name} synthesized at {s['lut']:,} LUT (at or above "
                        f"{s['threshold']:,}) and has no fit record: "
                        f"{fit.large_links_note()}. asp fit cannot build the {harness} "
                        "harness's kernel, so no fit record can be made for it here; "
                        "--no-fit-check links anyway")
        return ""
    from .operator import cli as op_cli
    from .operator import composite

    combined = composite.fit_gate(root, names)  # a kernel of several studies' units
    if combined:
        return combined
    values = op_cli.kernel_point(args, root)[2]  # a fit counts at the point being built
    point = fit.build_point(root, values) if values else None
    for name in names:
        if name in op_kernel.BUILTIN_UNITS or composite.split(name, root)[0] is not None:
            continue  # another study's unit: composite.fit_gate looked in its own study
        s = fit.status(root, name, point)
        if not s["large"] or s["fit"] is not None:
            continue
        return (f"{name} synthesized at {s['lut']:,} LUT (at or above {s['threshold']:,}) and "
                "no asp fit record with a verdict, at this point, of a kernel holding it "
                f"exists: {fit.large_links_note()}. Run `asp fit` first (tens of minutes: "
                "routability, congestion and a clock; it takes this command's kernel "
                "options), or pass --no-fit-check to link anyway")
    return ""


# asp deploy build options only the operator kernel reads (operator/build_options.py and
# --soft-reset); the stream and memory-path builds would ignore them and link anyway
OPERATOR_ONLY = ("package_only", "engines", "dispatch", "engine_pcs", "bind", "strategy",
                 "slr", "profile", "ila", "phys_opt", "no_dense_small", "sequencer",
                 "soft_reset")


def operator_only_given(args: argparse.Namespace) -> list[str]:
    """The operator-only options (:data:`OPERATOR_ONLY`) set on this command line."""
    return ["--" + k.replace("_", "-") for k in OPERATOR_ONLY
            if getattr(args, k, None) not in (None, False, [])]


def _deploy_build(args: argparse.Namespace) -> int:
    root = _study_dir(False)
    harness = _harness_name(root) or "memory-path"
    given = operator_only_given(args) if harness != "operator" else []
    if given:  # refused before the fit gate, the vendor slot and any packaging
        print(f"asp deploy build: {', '.join(given)}: option(s) of the operator kernel only; "
              f"the {harness} harness's build reads none of them and would package and "
              "start the link without them. Nothing was packaged or launched.")
        return 2
    why = fit_gate(root, args)
    if why:
        print(f"asp deploy build: {why}")
        return 2
    return _deploy_build_job(args)


def build_identity(root: Path | None, unit: str | None, sources: list[str]
                   ) -> dict[str, Any]:
    """What a card build records of the study's unit, so a card run can tell whether the
    study still holds it (:func:`unit_identity`): ``study_units`` (the unit's sources
    inside the study by sha256, the shape ``bridge.engine_run.files_match`` reads) and
    ``unit_params`` (the study's parameters at its default point; a ``--set`` point is in
    ``study_params``). Empty without a study unit (the harness's own units)."""
    if root is None or not unit:
        return {}
    import hashlib

    base = root.resolve()
    digests: dict[str, str] = {}
    for src in sources:
        path = Path(src).resolve()
        try:
            path.relative_to(base)
        except ValueError:
            continue  # a library file: the package's, compared by engine_run as such
        digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    out: dict[str, Any] = {"study_units": {unit: {"study": str(base),
                                                  "sources_sha256": digests}}}
    if (root / "model" / "config.py").is_file():
        from agentsparse.flow import params as flow_params

        try:
            out["unit_params"] = {unit: flow_params.base(root)}  # no ASP_PARAMS, no --set
        except flow_params.ParamError as exc:
            raise SystemExit(f"model/config.py: {exc}") from None
    return out


@slots.holding("asp deploy build", kind="link")  # one vendor slot from packaging to the
# link (handed on), declaring a link's memory from the start
def _deploy_build_job(args: argparse.Namespace) -> int:
    from .memory_path.fpga import build

    if (sroot := _stream_root()) is not None:
        from .stream import cli as stream_cli

        return stream_cli.deploy_build(args, sroot)
    root = _study_dir(False)
    if _harness_name(root) == "operator":
        from .operator import cli as op_cli

        return op_cli.deploy_build(args, root, _build_dir(args))
    sdef = StudyDefaults(root)
    sdef.apply(args)
    units = _units(args, [])
    overrides, study_over = split_sets(args.set, root)
    bdir = _build_dir(args)
    includes = list(sdef.includes)
    if study_over:
        study_point(root, study_over, bdir / "study_gen")
        includes.insert(0, str(bdir / "study_gen"))
    prep = build.prepare(bdir, units=units, name=args.name,
                         extra_sources=args.src or [], include_dirs=includes,
                         bank=args.bank, overrides=overrides or None,
                         study_params=study_over or None,
                         **build_identity(root, sdef.unit, args.src or []))
    print(f"kernel {prep['name']}: units {units} (UNIT_SEL = index), HBM[{prep['bank']}]")
    pkg = build.package_xo(prep)
    if not pkg.get("ok"):
        print(json.dumps(pkg, indent=1))
        return 0 if pkg.get("ok") is None else 1
    print(f"packaged {pkg['xo']} in {pkg['duration_s']} s")
    link = build.start_link(prep, detach=not args.wait)
    print(json.dumps(link, indent=1, default=str))
    if link.get("detached"):
        print(f"link running; `asp deploy status --build-dir {prep['build_dir']}` reports it")
    return 0 if link.get("ok") else 1


def _deploy_status(args: argparse.Namespace) -> int:
    from .memory_path.fpga import build

    if (sroot := _stream_root()) is not None and not args.build_dir:
        from .stream import cli as stream_cli

        args.build_dir = str(stream_cli._deploy_dir(args, sroot))
    st = build.status(_build_dir(args))
    print(json.dumps(st, indent=1, default=str))
    return 0 if st.get("state") in ("done", "linking", "packaged", "prepared") else 1


def card_lock_shell(named: str, shell: str, timeout_s: float = 600.0) -> str:
    """``shell`` run under the card lock ``named`` (``asp deploy run --lock F``): under the
    workspace lock first when the host has one, so a named lock never runs beside the
    workspace's other card users (``runtime.card.flock_prefix``; before 2026-11-26 F alone
    was taken), each wait bounded by ``timeout_s`` (``--lock-timeout``). A lock a parent of
    this process holds stops the command at once (it would wait on that parent), with the
    way out on one line; ``ASP_CARD_LOCK_HELD=1``: the workspace lock is not taken."""
    from agentsparse.runtime.card import CardLockError, flock_prefix

    try:
        prefix = flock_prefix(named, timeout_s)
    except CardLockError as exc:
        raise SystemExit(f"asp deploy run: {exc}") from None
    return f"exec {shlex.join(prefix)} bash -c {shlex.quote(shell)}" if prefix else shell


def card_lock_note(args: argparse.Namespace, proc: Any) -> str:
    """A line for a point whose shell ended because a card lock wait ran out (exit
    ``runtime.card.LOCK_WAIT_EXIT``), else ''."""
    from agentsparse.runtime.card import LOCK_WAIT_EXIT, lock_wait_note

    if not args.lock or getattr(proc, "returncode", None) != LOCK_WAIT_EXIT:
        return ""
    return "\n" + lock_wait_note(args.lock, args.lock_timeout)


def _xrt_setup() -> str | None:
    from agentsparse.hwtools.site import load_site, tool_path

    site = load_site().get("xrt_setup")
    if site:
        return site
    xbutil = tool_path("xbutil")
    cand = Path(xbutil).resolve().parents[1] / "setup.sh" if xbutil else None
    return str(cand) if cand and cand.exists() else None


def bitstream_build(xclbin: Path, build_dir: str | None) -> tuple[Path, dict[str, Any]]:
    """The ``build.json`` of the bitstream that runs: the one beside ``xclbin`` (the build
    that made it), never another directory's. ``build_dir``: the ``--build-dir`` the
    command was given; an error unless it is the bitstream's own directory or holds the
    same ``build.json`` (a run of one build recorded with another's parameters, found in
    review: BEAT_W 256 recorded for a 512 build)."""
    bjson = xclbin.with_name("build.json")
    try:
        info = json.loads(bjson.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"no readable build.json beside {xclbin} ({exc}): the parameters "
                         "of a card run come from the build that made the bitstream") from None
    if build_dir:
        given = Path(build_dir).resolve()
        if given != xclbin.parent.resolve():
            try:
                theirs = json.loads((given / "build.json").read_text())
            except (OSError, json.JSONDecodeError):
                theirs = None
            if theirs != info:
                raise SystemExit(
                    f"--build-dir {given} and --xclbin {xclbin} name different builds (its "
                    f"build.json is {'missing' if theirs is None else 'another'}): give "
                    "--xclbin alone (its build.json beside it is used) or the --build-dir "
                    "it was linked in")
    why = not_this_build(xclbin, info)
    if why:
        raise SystemExit(f"{xclbin}: {why}")
    return bjson, info


#: written by the link script beside build.json when the link succeeded: the sha256 of the
#: bitstream that build made (``fpga.build.link_script``, builds since 2026-11-25)
XCLBIN_DIGEST = "xclbin.sha256"


def not_this_build(xclbin: Path, info: dict[str, Any]) -> str:
    """Why the ``build.json`` beside ``xclbin`` does not describe it (``""``: it does). With
    the digest the link wrote (:data:`XCLBIN_DIGEST`): the file's sha256 must be that one
    (a bitstream copied beside another build's build.json is not that build). Without it
    (or with an empty or unreadable one),
    in a build directory that was not moved (``build_dir`` is where build.json lies), the
    bitstream must be the one build.json names (``xclbin``)."""
    from agentsparse.results.card_identity import _sha256

    digest_file = xclbin.with_name(XCLBIN_DIGEST)
    try:  # an empty or unreadable digest file is no digest: the path rule below decides
        want = (digest_file.read_text(errors="replace").split() or [""])[0].lower()
    except OSError:
        want = ""
    if want:
        have = _sha256(xclbin) or ""
        if want != have:
            return (f"its sha256 {have[:12]} is not the {want[:12]} the link beside it wrote "
                    f"({digest_file.name}): another build's bitstream; run it from its own "
                    "build directory")
        return ""
    named, home = info.get("xclbin"), info.get("build_dir")
    if named and home and Path(home).resolve() == xclbin.parent.resolve() \
            and Path(named).resolve() != xclbin.resolve():
        return (f"the build.json beside it describes {Path(named).name}, not {xclbin.name}: "
                "run the bitstream its build.json names, or from its own build directory")
    return ""


def card_tools(xclbin: Path, result: dict[str, Any], build_info: dict[str, Any],
               root: Path | None, unit: str, study_unit: str | None) -> dict[str, str]:
    """What ran on the card for one point, as every card-run record names it
    (``results.card_identity``, the engine-run path's helper): the bitstream's sha256 and
    UUID read from the binary, the run's start against ``link_finished.txt``, the UUID the
    card held while the point's host still had it open (``result["loaded"]``, read by the
    card host under the run's lock; missing: UNVERIFIED), and for the study's unit what
    the build compiled against the study now (:func:`unit_identity`)."""
    from agentsparse.results.card_identity import card_identity

    loaded = result.get("loaded")
    if not isinstance(loaded, dict):
        loaded = {"error": "the card host did not say which xclbin the card held"}
    out = card_identity(xclbin, started=result.get("started"), loaded=loaded)
    out["identity_read"] = "run"
    out.update(unit_identity(build_info, unit, root, study_unit))
    return out


def unit_identity(build_info: dict[str, Any], unit: str, root: Path | None,
                  study_unit: str | None) -> dict[str, str]:
    """For the study's own unit: whether the study holds what the bitstream was built
    from (``bridge.engine_run.files_match`` on ``build.json``'s ``study_units`` /
    ``unit_params``: ``unit_matches_bitstream``, ``unit_files_compared``,
    ``unit_match_scope``, ``build_unit_sha256``); ``unknown: ...`` for a build that names
    no study unit (built before 2026-11-25); ``{}`` for the harness's own units."""
    from agentsparse.bridge import engine_run

    if unit != study_unit:
        return {}
    built = engine_run.build_unit(build_info, unit)
    if not built:
        return {"unit_matches_bitstream": f"unknown: build.json names no study unit {unit}"}
    out = {"build_unit_sha256": engine_run.build_unit_sha256(built)}
    if root is not None:
        match, n = engine_run.files_match(root, built)
        out.update(unit_matches_bitstream=match, unit_files_compared=str(n),
                   unit_match_scope=engine_run.MATCH_SCOPE)
    return out


def _deploy_run(args: argparse.Namespace) -> int:
    from agentsparse.hwtools import xrt
    from agentsparse.results.card_identity import emulation_refusal

    from .memory_path.fpga import build

    emulated = emulation_refusal()
    if emulated:  # any harness: the records would put an emulator's numbers at fpga
        print(f"asp deploy run: {emulated}. Nothing was run.")
        return 2
    if _harness_name(_study_dir(False)) == "operator":
        from .operator import cli as op_cli

        root = _study_dir(False)
        return op_cli.deploy_run(args, root, _build_dir(args), _labels(args),
                                 None if args.no_record else _study_dir(True))
    if (sroot := _stream_root()) is not None:
        from .stream import cli as stream_cli

        return stream_cli.deploy_run(args, sroot, _labels(args),
                                     None if args.no_record else sroot)
    root = _study_dir(False)
    sdef = StudyDefaults(root)
    pts = _points(args.points or sdef.points)
    sdef.apply(args, pts)
    labels = _labels(args)
    if args.xclbin:
        xclbin = Path(args.xclbin).resolve()
        if not xclbin.exists():
            raise SystemExit(f"no bitstream at {xclbin}")
    else:
        bdir = _build_dir(args)
        st0 = build.status(bdir)
        xclbin = Path(st0["xclbin"])
        if not xclbin.exists():
            raise SystemExit(f"no bitstream at {xclbin} (state: {st0.get('state')})")
    # the build that made this bitstream: its parameters, units and clock (bitstream_build)
    bjson, build_info = bitstream_build(xclbin, args.build_dir)
    st = build.status(xclbin.parent)
    missing = sorted({spec["unit"] for spec in pts} - set(build_info["units"]))
    if missing:
        raise SystemExit(
            f"unit(s) {missing} are not in bitstream {xclbin} (it holds {build_info['units']}): "
            "a new unit needs a new bitstream, `asp deploy build` (about 1 min to package, "
            "45-90 min to link), then `asp deploy run` against that build")
    setup = _xrt_setup()
    if not setup:
        raise SystemExit("XRT setup script not found (site key xrt_setup or xbutil's tree)")
    sd = None if args.no_record else _study_dir(True)
    clk = args.clk_mhz or st.get("achieved_mhz") or build_info["clk_mhz"]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(PACKAGE_ROOT), env.get("PYTHONPATH", "")])
    runs: list[dict[str, Any]] = []
    failed = 0
    for spec in pts:
        cmd = [sys.executable, "-m", "agentsparse.harness.memory_path.host.run_point",
               "--xclbin", str(xclbin), "--build-json", str(bjson), "--card", str(args.card),
               "--unit", spec["unit"], "--point", json.dumps(spec.get("point", {})),
               "--mode", spec.get("mode", "sink"), "--clk-mhz", str(clk)]
        if "throttle" in spec:
            cmd += ["--throttle", str(spec["throttle"])]
        if spec.get("job_ref"):
            cmd += ["--job-ref", spec["job_ref"]]
        if spec.get("with_baseline"):
            cmd.append("--with-baseline")
        if spec.get("baseline_ref"):
            cmd += ["--baseline-ref", spec["baseline_ref"]]
        shell = f"source {shlex.quote(setup)} >/dev/null 2>&1; exec {shlex.join(cmd)}"
        if args.lock:  # with the workspace lock first, when the host has one
            shell = card_lock_shell(args.lock, shell, args.lock_timeout)
        proc = launch.shell(shell, env=env, timeout=args.timeout)
        result, why = xrt._parse_result_line(proc.stdout)
        if result is None:
            failed += 1
            print(f"point {spec}: {why}{card_lock_note(args, proc)}\n"
                  f"{(proc.output if proc.ran else proc.why())[-2000:]}")
            continue
        failed += not result["ok"]
        for r in result["runs"]:
            r["clk_mhz"] = result["clk_mhz"]
            r["card_tools"] = card_tools(xclbin, result, build_info, root, r["unit"],
                                         sdef.study_unit)
        runs.extend(result["runs"])
    if args.json:
        print(json.dumps(runs, indent=1, default=str))
    else:
        print(_summary(runs))
    if sd is not None and runs:
        tools = {"xrt": xrt.check().get("version") or "unknown", "clk_mhz": str(clk)}
        n = _record(sd, runs, build_info["params"], "fpga", tools, [], [str(xclbin)], False,
                    labels, build_info.get("study_params"))
        print(f"{n} records appended to {sd / 'results' / 'records.jsonl'}")
        unver = sum(1 for r in runs if r["card_tools"].get("identity_verified") != "true")
        if unver:
            why = "; ".join(dict.fromkeys(str(r["card_tools"].get("identity_unverified"))
                                          for r in runs
                                          if r["card_tools"].get("identity_verified") != "true"))
            print(f"IDENTITY UNVERIFIED for {unver} record(s): {why}")
    return 1 if failed else 0


def _deploy_cost(args: argparse.Namespace) -> int:
    from .memory_path.fpga import build, cost

    if (sroot := _stream_root()) is not None:
        from .stream import cli as stream_cli

        return stream_cli.deploy_cost(args, sroot, None if args.no_record else sroot)
    bdir = _build_dir(args)
    if not (bdir / "build.json").is_file():
        raise SystemExit(f"no build.json in {bdir}: pass the bitstream's --build-dir")
    info = json.loads((bdir / "build.json").read_text())
    st = build.status(bdir)
    if st.get("state") != "done" and not args.dcp and not (bdir / "cost").is_dir():
        raise SystemExit(f"build {bdir} is {st.get('state')}: cost needs a finished link")
    sd = None if args.no_record else _study_dir(True)
    costs = cost.measure(bdir, info, dcp=args.dcp, rerun=args.rerun)
    if not costs.get("ok"):
        print(json.dumps(costs, indent=1, default=str))
        return 0 if costs.get("ok") is None else 1
    if args.json:
        print(json.dumps(costs, indent=1, default=str))
    else:
        rows = ["instance          lut     lut_mem  ff      bram   uram  dsp"]
        named = {**costs["units"], "wrapper": costs["wrapper"], "kernel": costs["kernel"]}
        for name, m in named.items():
            rows.append(f"{name:<17} {m['lut']:<7} {m['lut_as_memory']:<8} {m['ff']:<7} "
                        f"{m['bram_tiles']:<6} {m['uram']:<5} {m['dsp']}")
        print("\n".join(rows))
        how = "reused" if costs["run"].get("reused") else "ran"
        print(f"report {costs['report']} (Vivado {how})")
    if sd is not None:
        try:
            recs = cost.record(sd, info, costs, units=args.unit or None)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        print(f"{len(recs)} records appended to {sd / 'results' / 'records.jsonl'}")
    return 0


def _example_groups() -> list[list[str]]:
    """The worked example (``replay.starter.WORKED_EXAMPLE``) in groups that go or stay
    together: each module with its testbench and property file, then the golden model,
    which every module's bench reads (kept with any kept module)."""
    from .replay.starter import WORKED_EXAMPLE

    mods = [Path(rel).stem for rel in WORKED_EXAMPLE if rel.startswith("hw/rtl/")]
    groups = [[rel for rel in WORKED_EXAMPLE
               if rel in (f"hw/rtl/{m}.sv", f"tb/{m}/test_{m}.py", f"hw/fv/{m}_props.sv")]
              for m in mods]
    grouped = {rel for g in groups for rel in g}
    return [*groups, [rel for rel in WORKED_EXAMPLE if rel not in grouped]]


def _git_unchanged(sd: Path, rel: str) -> bool:
    """``rel`` is tracked and equal to HEAD in the index and the working tree (not
    modified, staged or untracked)."""
    from agentsparse.hwtools import launch

    if launch.git(["ls-files", "--error-unmatch", rel], cwd=sd, timeout=30).returncode != 0:
        return False
    return launch.git(["diff", "--quiet", "HEAD", "--", rel], cwd=sd,
                      timeout=30).returncode == 0 and launch.git(
        ["diff", "--quiet", "--cached", "HEAD", "--", rel], cwd=sd, timeout=30).returncode == 0


def drop_worked_example(sd: Path, kind: str) -> list[str]:
    """Remove the template's worked example while ``[study] top`` is still its top
    (``sparsify_unit``), as the replay and operator starters do, and restart
    ``walkthrough.md`` when the whole example went and it is still the example's text;
    prints what it did and returns the removed paths. A module of the example with a
    modified, staged or untracked file stays with its bench and property file (and the
    golden model stays with any module); outside a git work tree nothing is removed (no
    way to tell an edited file from the template's). The stream and memory-path starters
    left the example, with ``[study] top`` on it: a study began by deleting 13 files and
    editing study.toml by hand."""
    from agentsparse.hwtools import launch

    if _study.load(sd).top != "sparsify_unit":
        return []  # the study has a top of its own, which may use the example's modules
    present = [rel for g in _example_groups() for rel in g if (sd / rel).is_file()]
    if not present:
        return []
    inside = launch.git(["rev-parse", "--is-inside-work-tree"], cwd=sd, timeout=30)
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        print("kept  the template's worked example (sparsify_unit): not a git work tree, so "
              "an edited file cannot be told from the template's; remove it by hand")
        return []
    removed, kept = [], []
    groups = _example_groups()
    keep = [any((sd / rel).is_file() and not _git_unchanged(sd, rel) for rel in g)
            for g in groups]
    keep[-1] = keep[-1] or any(keep[:-1])  # the golden model, while a module stays
    for g, k in zip(groups, keep, strict=True):
        for rel in g:
            path = sd / rel
            if not path.is_file():
                continue
            if k:
                kept.append(rel)
                continue
            path.unlink()
            removed.append(rel)
            if path.parent.name not in ("rtl", "model") and not any(path.parent.iterdir()):
                path.parent.rmdir()
    walk = sd / "walkthrough.md"
    if removed and not kept and walk.is_file() and "sparsify_unit" in walk.read_text() \
            and _git_unchanged(sd, "walkthrough.md"):
        walk.write_text(f"# Walkthrough: {sd.name} ({kind} unit)\n\nOne section per module, "
                        "headed by its name (contract `hardware-style.md`, rule G4).\n")
    for rel in removed:
        print(f"removed {rel} (the template's worked example)")
    for rel in kept:
        print(f"kept (modified): {rel} (the worked example's, changed or kept with a changed "
              "file of its module)")
    return removed


def top_to_unit(sd: Path, unit: str) -> bool:
    """Make ``unit`` the study's ``[study] top`` when the top's source is gone (the worked
    example removed); a top of the study's own is kept. True when changed."""
    from .replay.starter import _set

    st = _study.load(sd)
    if st.top == unit or (sd / "hw" / "rtl" / f"{st.top}.sv").is_file():
        return False
    path = sd / "study.toml"
    path.write_text(_set(path.read_text(), "study", "top", unit))
    return True


def _describe(args: argparse.Namespace) -> int:
    from . import describe

    name = args.name
    if name is None:
        try:
            name = str(_study.load().harness.get("name") or "")
        except _study.StudyError:
            name = ""
    if not name or name == "none":
        print("asp harness describe: name a harness: " + ", ".join(describe.PACKAGES))
        return 2
    try:
        print(describe.describe(name), end="")
    except describe.DescribeError as exc:
        print(f"asp harness describe: {exc}")
        return 2
    return 0


def _init(args: argparse.Namespace) -> int:
    sd = _study_dir(True)
    assert sd is not None
    st = _study.load(sd)
    name = str(args.harness or st.harness.get("name") or "none")
    if name == "replay":
        return _init_replay(sd, args.unit_name)
    if name == "stream":
        from .stream import cli as stream_cli

        return stream_cli.init(sd, args.unit_name)
    if name == "operator":
        from .operator import cli as op_cli

        return op_cli.init(sd, args.unit_name, getattr(args, "starter", None) or "passthrough",
                           flavor=getattr(args, "flavor", None),
                           writes=bool(getattr(args, "writes", False)))
    if name == "mem-ctrl":
        from .mem_ctrl import cli as mem_ctrl_cli

        return mem_ctrl_cli.init(sd, args.unit_name)
    if name not in ("memory-path", "none"):
        print(f"asp harness init: no starter for harness {name!r} (memory-path, replay, "
              "stream, mem-ctrl, operator)")
        return 2
    from .memory_path import starter

    unit = args.unit_name or re.sub(r"[^a-z0-9_]", "_", st.name.lower())
    if unit not in starter.BUILTIN_UNITS:
        drop_worked_example(sd, "memory-path")
    out = starter.init(sd, unit)
    for path in out["written"]:
        print(f"wrote {path}")
    for path in out["kept"]:
        print(f"kept  {path} (exists)")
    if unit not in starter.BUILTIN_UNITS and top_to_unit(sd, unit):
        print(f"set [study] top = \"{unit}\" in study.toml")
    print(f"next: asp harness sim   (unit {unit} and the baseline, against the memory model)")
    return 0


def _init_replay(sd: Path, cell: str | None) -> int:
    from agentsparse.bridge.errors import BridgeError

    from .replay import starter

    try:
        out = starter.init(sd, cell or "mul_starter")
    except BridgeError as exc:  # before anything is written (it was a traceback)
        print(f"asp harness init: the replay starter needs the torch-model-injector: {exc}")
        return 2
    for path in out["removed"]:
        print(f"removed {path} (the template's worked example)")
    for path in out["written"]:
        print(f"wrote {path}")
    for path in out["kept"]:
        print(f"kept  {path} (exists or modified)")
    print(f"next: asp regress --through sim_rtl; asp replay run --through sim; "
          f"asp replay run --grid T=0,2,4   (cell {out['cell']} against mul_exact)")
    return 0


# ── registration ────────────────────────────────────────────────────────────────────────


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--unit", action="append", metavar="TOP",
                   help="unit top in the kernel (repeatable; the baseline is always unit 0)")
    p.add_argument("--src", action="append", metavar="FILE",
                   help="RTL source added to the unit's own (its instantiation closure "
                   "under hw/rtl and [harness] sources; repeatable; never replaces them); "
                   "memory-path, stream and mem-ctrl: the operator harness ignores it")
    p.add_argument("--set", action="append", metavar="K=V",
                   help="parameter override (repeatable): a harness parameter (BEAT_W=512, "
                   "OUT_BEATS=2) or a study parameter of model/config.py; unknown names are "
                   "an error")


def register(subparsers: argparse._SubParsersAction) -> None:
    from agentsparse.flow.records import add_label_args

    from .operator import seq_cli  # asp seq dis|trace (the on-card call sequencer)

    seq_cli.register(subparsers)
    hp = subparsers.add_parser("harness", help="landing-spot harness simulation")
    hsub = hp.add_subparsers(dest="harness_command", metavar="<harness-command>")
    sim = hsub.add_parser("sim", help="simulate units and the baseline in the study's harness "
                          "(memory-path: against the calibrated memory model; stream: "
                          "between its source and consumer) (tier sim_rtl)")
    _common(sim)
    sim.add_argument("--points", metavar="FILE", help="points file (default: the example)")
    sim.add_argument("--build-dir", metavar="DIR")
    sim.add_argument("--estimate", action="store_true",
                     help="also record the model-tier estimate of every run")
    sim.add_argument("--memory", metavar="PRESET",
                     help="memory model preset: hbm_u280_banks2 (default), hbm_u280_banks or "
                     "hbm_u280 (also ASP_MP_MEMORY; harness.md); "
                     "every record names its preset in params.memory")
    sim.add_argument("--no-record", action="store_true")
    sim.add_argument("--json", action="store_true")
    sim.add_argument("--level", choices=("kernel", "unit"), default="kernel",
                     help="operator harness: kernel (default; the whole shell, points file) "
                     "or unit (each study unit's own top testbench in the harness's "
                     "OperatorUnitEnv against the card memory model, at the --set point; "
                     "its report_traffic metrics recorded as behaviour)")
    sim.add_argument("--backend", choices=("sim", "fastsim"), default="sim",
                     help="operator, kernel level: the runtime backend (sim: cocotb; "
                     "fastsim: the compiled testbench, same cycles, with per-frame results "
                     "for capture points and points with \"per_frame\": true)")
    sim.add_argument("--no-baseline", action="store_true",
                     help="operator, unit level: do not run the baseline")
    from .operator.build_options import add_sim_engine_options

    add_sim_engine_options(sim)  # operator: --engines U=N, --engine-pcs, --dispatch, --bind
    add_label_args(sim)
    sim.set_defaults(func=_sim)
    ini = hsub.add_parser("init", help="give this study its starter by study.toml [harness] "
                          "name: a unit (memory-path, stream, operator, mem-ctrl: experimental) "
                          "or a cell (replay)")
    ini.add_argument("unit_name", nargs="?", metavar="UNIT",
                     help="unit or cell name (default: the study name; replay: mul_starter)")
    ini.add_argument("--harness", choices=("memory-path", "replay", "stream", "mem-ctrl",
                                           "operator"),
                     help="harness to start from (default: study.toml [harness] name; mem-ctrl is "
                     "EXPERIMENTAL, a model controller: simulation and cost only)")
    ini.add_argument("--starter", choices=("passthrough", "frame"),
                     help="operator: the starter unit (passthrough: a copy of op_passthrough, "
                     "the default; frame: a frame unit with descriptor, G <= 4 queries of 128 "
                     "int8, resident pages, captures and harness points)")
    ini.add_argument("--flavor", choices=("rtl", "hls"),
                     help="operator, --starter frame: the unit in RTL or in C++ for Vitis "
                     "HLS (default: the study's flavor; hls needs an hls study)")
    ini.add_argument("--writes", action="store_true",
                     help="operator, --starter frame --flavor hls: the unit's write variant "
                     "(STORE: each output frame also into a resident log through the slot's "
                     "write port)")
    ini.set_defaults(func=_init)
    desc = hsub.add_parser("describe", help="a harness's ports, parameters, width rules and "
                           "baseline, to write the contract's Interface against (before "
                           "`harness init`)")
    desc.add_argument("name", nargs="?", metavar="HARNESS",
                      help="memory-path, stream, operator, mem-ctrl or replay (default: "
                      "study.toml [harness] name)")
    desc.set_defaults(func=_describe)
    from .stall import cli as stall_cli  # asp harness stall (a generated task's RTL)

    stall_cli.register(hsub)
    hp.set_defaults(func=lambda a: (hp.print_help(), 2)[1])

    dp = subparsers.add_parser("deploy", help="build the harness bitstream; run on the card")
    dsub = dp.add_subparsers(dest="deploy_command", metavar="<deploy-command>")
    b = dsub.add_parser("build", help="package the kernel and start the v++ link")
    _common(b)
    b.add_argument("--name", default="mp_krnl", help="kernel name")
    b.add_argument("--bank", type=int, default=0, help="HBM bank of the kernel's master")
    b.add_argument("--build-dir", metavar="DIR")
    b.add_argument("--wait", action="store_true", help="link in the foreground")
    b.add_argument("--no-fit-check", action="store_true",
                   help="link a large unit that has no asp fit record (docs/fit.md)")
    b.add_argument("--soft-reset", action="store_true",
                   help="operator: add the soft-reset register (op_soft_reset) to the kernel")
    from .operator.build_options import add_build_options  # engines, link options

    add_build_options(b)
    b.set_defaults(func=_deploy_build)
    s = dsub.add_parser("status", help="state of a build (linking, done, WNS, clock)")
    s.add_argument("--name", default="mp_krnl")
    s.add_argument("--build-dir", metavar="DIR")
    s.set_defaults(func=_deploy_status)
    r = dsub.add_parser("run", help="run points on the card, bit-exact checked (tier fpga)")
    r.add_argument("--points", metavar="FILE")
    r.add_argument("--name", default="mp_krnl")
    r.add_argument("--build-dir", metavar="DIR")
    r.add_argument("--xclbin", metavar="FILE")
    r.add_argument("--card", type=int, default=0)
    r.add_argument("--clk-mhz", type=float, help="override the kernel clock")
    r.add_argument("--lock", metavar="FILE", help="flock this file around every point (with "
                   "the workspace card lock first, when the host has one)")
    r.add_argument("--lock-timeout", type=float, default=600.0, metavar="S",
                   help="longest wait for each card lock of --lock (default 600 s)")
    r.add_argument("--timeout", type=int, default=600, help="seconds per point")
    r.add_argument("--no-record", action="store_true")
    r.add_argument("--json", action="store_true")
    add_label_args(r)
    r.set_defaults(func=_deploy_run)
    c = dsub.add_parser("cost", help="per-unit LUT/FF/BRAM inside the routed bitstream "
                        "(opens the kept checkpoint in Vivado, about 10 min; tier fpga)")
    c.add_argument("--name", default="mp_krnl")
    c.add_argument("--build-dir", metavar="DIR")
    c.add_argument("--unit", action="append", metavar="NAME",
                   help="unit to record as candidate (repeatable; default: every unit but "
                   "the pass-through, which is recorded as their baseline)")
    c.add_argument("--dcp", metavar="FILE", help="routed checkpoint (default: the link's)")
    c.add_argument("--rerun", action="store_true", help="run Vivado even if reports exist")
    c.add_argument("--no-record", action="store_true")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=_deploy_cost)
    dp.set_defaults(func=lambda a: (dp.print_help(), 2)[1])
