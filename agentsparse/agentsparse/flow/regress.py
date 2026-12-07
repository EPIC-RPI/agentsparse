"""``asp regress``: the definition of working (contract ``study.md``).

Cheapest first, stop at the first failure: parameter mirror, golden tests (and
``model/check_agreement.py`` when present), lint (when ``agentsparse.lint`` is installed),
simulation bit-exact against the golden model, synthesis feedback at ``[target] clk_mhz``
(negative slack fails), and the seam check when ``study.toml`` has a ``[seam]`` section.
A tool absent on the host is reported as skipped, not failed. Every number becomes a
record in ``results/records.jsonl``.

Steps per flavor (``--through`` stops after the named one; aliases in ``ALIASES``)::

    rtl  mirror  golden  lint  sim_rtl  prove  [harness]  synth_fpga  [route_fpga]  seam
    hls  mirror  golden  lint  sim_c  hls  [stall]  sim_rtl  cosim  prove  [harness]
         synth_fpga  [route_fpga]  seam

``sim_rtl`` runs every ``tb/<module>/`` testbench, with the property files
``hw/fv/<module>_props.sv`` (and the library's) bound in as live assertions; ``prove``
runs ``asp prove`` on them (SymbiYosys): a counterexample fails it, an unknown verdict or
no property file is a gap (exit 3), as a missing tool is; ``synth_fpga`` is Vivado
out-of-context synthesis plus the yosys estimate (rtl) or Vitis csynth (hls);
``route_fpga`` continues through place and route. ``stall`` (hls, with ``study.toml
[stall]``) runs the stall check on the generated RTL under seeded back-pressure, with the
words the C testbench wrote (``harness.stall.step``): a deadlock fails it. In the hls
flavor ``hls`` is Vitis
csynth (its estimate a record), the generated RTL exported with a manifest and linted
(semantic checks on it, every rule on the hand-written wrapper ``hw/rtl/<top>.sv``); the
steps after it are the rtl flavor's on the wrapper plus the generated files (``flow.hls``),
and their records say the RTL is generated (``tools.rtl_origin``). ``cosim`` is Vitis'
co-simulation of the synthesized project (its own simulator and the C testbench, no
Vivado), under a watchdog that ends it when it stops making progress (``flow.cosim_watch``,
``study.toml [cosim]``). ``--through cosim`` always runs it; a run through a later step
runs it only for a study that declares ``[cosim]``. A study with several
units (``[study] units``) selects one with ``unit``: synthesis then builds that unit (its
records name it; ``build/<point>/synth/<unit>/``) and simulation runs the testbenches of
the modules it instantiates, the unit's own last. Each Vivado record also carries the cost
of the top's direct children (``lut__<instance>``, ``ff__<instance>``, ... from
``report_utilization -hierarchical`` of the same run) and cites
``synth/hierarchy_<synth|route>.json`` (two levels, with LUT/FF shares); the headline numbers
are the flat report's, unchanged. A testbench's ``bench.mark()`` events are returned in the
``sim_rtl`` step's data (``marks``). A point with overrides runs entirely in
``build/<point>/`` with its headers in ``build/<point>/gen/``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import arch, exits
from agentsparse import study as study_mod
from agentsparse.hwtools import launch, sim_init, vivado
from agentsparse.hwtools.sim import bench_error_metrics
from agentsparse.hwtools.site import load_site

from . import hls, params, rtl
from .records import Recorder, labels

# est_fpga and route_fpga are rungs of the synthesis step, not steps of their own: it stops
# after the yosys estimate (--through est_fpga, no vendor tool) or continues through place
# and route (--through route_fpga)
ORDER = {
    "rtl": ["mirror", "golden", "lint", "sim_rtl", "prove", "harness", "est_fpga",
            "synth_fpga", "route_fpga", "seam"],
    "hls": ["mirror", "golden", "lint", "sim_c", "hls", "stall", "sim_rtl", "cosim",
            "prove", "harness", "synth_fpga", "route_fpga", "seam"],
}
DEFAULT_THROUGH = {"rtl": "synth_fpga", "hls": "synth_fpga"}
ALIASES = {"model": "golden", "sim": None, "synth": "synth_fpga", "csynth": "hls",
           "route": "route_fpga", "impl": "route_fpga", "csim": "sim_c"}
TAIL = 12
# seconds for each sby task of the prove step when neither study.toml [prove] timeout nor
# the property file's '// prove: timeout=S' sets it (asp prove's own default is 300)
PROVE_TIMEOUT = 120
# The record note of the yosys estimate: about this record only. The tool's general
# calibration (numbers measured on other designs, hwtools.synth.YOSYS_XILINX_CALIBRATION)
# stays in the wrapper's result and docs/tool-results.md, never in a study's record.
YOSYS_NOTE = ("yosys synth_xilinx estimate of this design; open-tool LUT counts differ from "
              "Vivado by a design-dependent factor: compare with this study's own Vivado "
              "records (asp results fidelity), never quote it as a Vivado number")


class FlowError(ValueError):
    """Bad arguments to the flow (unknown tier for the flavor, and the like)."""


def through_step(flavor: str, through: str | None) -> str:
    """Canonical step name for ``--through`` in this flavor."""
    if through is None:
        return DEFAULT_THROUGH[flavor]
    name = ALIASES.get(through, through)
    if through == "sim":
        name = "sim_rtl" if flavor == "rtl" else "sim_c"
    if name not in ORDER[flavor]:
        raise FlowError(f"--through {through!r} is not a step of the {flavor} flavor; "
                        f"steps: {ORDER[flavor]}")
    return name


@dataclass
class Step:
    name: str
    # pass, fail, skip; estimated: the tool was absent and an estimate stood in (no
    # verdict, e.g. no timing); partial: the tool was absent and a substitute check ran
    status: str = "pending"
    detail: str = ""
    seconds: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail,
                "seconds": self.seconds, **({"data": self.data} if self.data else {})}


class Run:
    """One regression of one design point."""

    def __init__(self, root: str | Path | None = None, *, overrides: dict[str, Any] | None = None,
                 through: str | None = None, regen: bool = False, record: bool = True,
                 fmax: bool = False, only: list[str] | None = None,
                 echo: Callable[[str], None] | None = print, role: str | None = None,
                 variant: str | None = None, baseline_set: dict[str, Any] | None = None,
                 record_as: list[dict[str, Any]] | None = None, unit: str | None = None,
                 coverage: bool = False, shell_io: bool = False,
                 io_delay_ns: tuple[float, float] | None = None,
                 records_to: Path | None = None, where_note: str = "",
                 seeds: str | None = None, keep_going: bool = False,
                 timeout_s: float | None = None) -> None:
        # records_to / where_note: a run in another checkout of the study (asp synth --rev,
        # flow.rev) records into the study's own file, its notes naming the checkout
        self.records_to = records_to
        self.where_note = where_note
        self.keep_going = keep_going  # sim_rtl: every testbench, all failures reported
        self.timeout_s = timeout_s  # one Vivado run's limit (None: hwtools.vivado.ooc_timeout)
        self.study = study_mod.load(root)
        self.root = self.study.root
        self.flavor = self.study.flavor
        self.units = study_units(self.study)
        if unit is not None and unit not in self.units:
            raise FlowError(f"--unit {unit}: not a unit of this study ({self.units}; "
                            "study.toml [study] units, else [study] top)")
        if unit is not None and unit != self.study.top and self.flavor != "rtl":
            raise FlowError("--unit selects among the units of an rtl study")
        self.unit = unit
        self.coverage = coverage
        self.seeds = sim_init.parse_seeds(seeds)  # sim_rtl on several seeds ([]: one run)
        self.top = unit or self.study.top
        self.overrides = dict(overrides or {})
        self.through = through_step(self.flavor, through)
        self.regen = regen
        self.fmax = fmax
        self.harness = str(self.study.harness.get("name") or "none")
        self.stall = self._stall_config()
        if shell_io and io_delay_ns is not None:
            raise FlowError("--shell-io and --io-delay: one or the other")
        self.io = rtl.shell_io(self.harness) if shell_io else None
        if shell_io and self.io is None:
            raise FlowError(f"--shell-io: no I/O timing is measured for the {self.harness} "
                            f"harness (known: {sorted(rtl.SHELL_IO)}); time the ports with "
                            "asp synth --io-delay IN,OUT (ns; docs/harnesses.md, \"Timed "
                            "ports\"), or asp synth --impl for the closest estimate")
        if io_delay_ns is not None:
            self.io = rtl.stated_io(io_delay_ns)
        elif not shell_io and (study_io := study_mod.io_delay_of(self.study.target)):
            # the study's default for its timed ports (study.md [target] io_delay_ns); the
            # command line (--io-delay, --shell-io) overrides it
            self.io = rtl.stated_io(study_io, source=rtl.STUDY_IO_SOURCE)
        self.only = only
        self.echo = echo or (lambda s: None)
        env_role, env_variant = labels()
        self.role = role or env_role
        self.variant = variant if variant is not None else env_variant
        if self.role == "baseline" and self.variant is None:
            self.variant = self.study.baseline.get("variant")
        self.record_as = record_as
        self.as_note = ""
        self._baseline_point(baseline_set)
        self.point = params.point_name(self.overrides)
        self.build = self.study.build_dir / self.point
        self.gen_dir = (self.root / params.HEADER[self.flavor].parent if not self.overrides
                        else self.build / "gen")
        # Include path: the point's own header first, then the committed gen/ directory,
        # which also holds headers the flow does not render per point (a harness study's
        # hw/rtl/gen/mp_params.svh). Without the second entry an overridden point (--set,
        # asp sweep) of a memory-path study could not find the harness header.
        committed_gen = self.root / params.HEADER[self.flavor].parent
        self.incdirs = [self.gen_dir] + ([committed_gen] if self.gen_dir != committed_gen
                                         else [])
        if self.flavor == "hls":  # the wrapper's params.svh, for the steps on the RTL
            self.incdirs.append(self.root / params.HEADER["rtl"].parent)
        self.clk_mhz = float(self.study.target.get("clk_mhz", 300))
        part = self.study.target.get("part", "site")
        self.part = None if part in (None, "", "site") else str(part)
        self.values: dict[str, Any] = {}
        self.record = record
        self.rec: Recorder | None = None
        self.steps: list[Step] = []
        self.ctx: dict[str, Any] = {}

    def _baseline_point(self, baseline_set: dict[str, Any] | None) -> None:
        """A baseline declared as a point of this unit (``[baseline] params`` or
        ``baseline_set``): with role baseline, run that point and record it with the
        candidate point's parameters, so ``vs_baseline`` pairs the two."""
        bparams = (dict(baseline_set) if baseline_set is not None
                   else self.study.baseline_params)
        if self.record_as is not None:
            self.as_note = (f"baseline run at {params.point_name(self.overrides)}; recorded "
                            "with the parameters of the candidate point it stands for")
            return
        if self.role != "baseline" or not bparams:
            return
        try:
            candidate = params.effective(self.root, self.overrides)
        except params.ParamError as exc:
            raise FlowError(str(exc)) from exc
        run_at = params.baseline_overrides(self.overrides, bparams, candidate)
        self.record_as = [candidate]
        self.as_note = (f"baseline: this unit at {_fmt_params(bparams)} (study.toml "
                        f"[baseline]), run at {params.point_name(run_at)}; recorded with "
                        "the candidate point's parameters")
        self.overrides = run_at

    def _stall_config(self) -> dict[str, Any] | None:
        """``[stall]`` checked (``harness.stall.step.config``), or None without it."""
        if "stall" not in self.study.raw:
            return None
        if self.flavor != "hls":
            raise FlowError("[stall] is a step of the hls flavor: it runs on the RTL Vitis "
                            "HLS generates, with the C testbench's words; on RTL of your "
                            "own run asp harness stall (no record)")
        from agentsparse.harness.stall import step as stall_step
        from agentsparse.harness.stall.ports import StallError

        try:
            return stall_step.config(self.study.raw["stall"])
        except StallError as exc:
            raise FlowError(f"study.toml {exc}") from exc

    # ── driver ──────────────────────────────────────────────────────────────────────────

    def planned(self) -> list[str]:
        order = ORDER[self.flavor]
        names = order[: order.index(self.through) + 1]
        if "route_fpga" in names:
            names.remove("route_fpga")  # the synthesis step runs through route instead
        if "est_fpga" in names:  # the synthesis step, stopping after the yosys estimate
            names = list(dict.fromkeys("synth_fpga" if n == "est_fpga" else n for n in names))
        if "harness" in names and not self._harness_step():
            names.remove("harness")  # an operator study with harness_points.json only
        if "cosim" in names and self.through != "cosim" and "cosim" not in self.study.raw:
            # co-simulation on the way to a later step only for a study that declares
            # [cosim] (an empty section is enough); --through cosim always runs it
            names.remove("cosim")
        if "stall" in names and getattr(self, "stall", None) is None:
            names.remove("stall")  # a study without [stall]: the steps as before it
        if self.only:
            names = [n for n in names if n in self.only]
        if self.study.seam and "synth_fpga" in names and "seam" not in names:
            names.append("seam")
        return names

    def run(self) -> dict[str, Any]:
        from agentsparse.results.records import package_version

        from . import framework

        started = time.monotonic()
        self.build.mkdir(parents=True, exist_ok=True)
        names = self.planned()
        self.echo(f"── study {self.study.name} ({self.flavor}), point {self.point}, "
                  f"through {self.through}")
        start_pkg = package_version()
        if self.record:
            from agentsparse.results.records import dirty_warning

            # the campaign's pin: the study the records go to (asp synth --rev runs in an
            # old revision's checkout, whose study.toml may pin another framework)
            pin_st = study_mod.load(self.records_to) if self.records_to is not None \
                else self.study
            pinned = framework.pin_problem(pin_st)
            if pinned and framework.pin_mode(pin_st) == "warn":
                self.echo(f"WARNING: {pinned}")  # recorded, each record marked off the pin
                pinned = ""
            if pinned:  # a campaign pinned to another framework: refuse before any step
                self.echo(f"REGRESS REFUSED: {pinned}")
                return {"ok": False, "study": self.study.name, "flavor": self.flavor,
                        "point": self.point, "overrides": self.overrides, "params": {},
                        "through": self.through, "failed_step": "framework",
                        "wall_seconds": 0.0, "build": str(self.build), "gaps": [],
                        "steps": [], "records": [], "role": self.role,
                        "variant": self.variant, "error": pinned}
            warning = dirty_warning(self.root)
            if warning:
                self.echo(warning)
        ok = True
        for i, name in enumerate(names, 1):
            step = Step(name)
            self.steps.append(step)
            t0 = time.monotonic()
            try:
                self.step_function(name)(step)
            except hls.GeneratedRtlError as exc:
                if (self.ctx.get("vitis") or {}).get("skipped") and \
                        not isinstance(exc, hls.GeneratedRtlEdited):
                    # the generated RTL is missing or stale only because Vitis HLS was
                    # skipped in this run: a gap, as the stall and cosim steps say (a
                    # generated file edited by hand is no tool's absence: it fails)
                    step.status, step.detail = "skip", f"Vitis HLS not available: {exc}"
                else:
                    step.status, step.detail = "fail", str(exc)
            except (ValueError, OSError) as exc:  # ParamError, StudyError, manifest
                step.status, step.detail = "fail", str(exc)
            step.seconds = round(time.monotonic() - t0, 1)
            mark = {"pass": "ok", "fail": "FAIL", "skip": "SKIPPED", "estimated": "ESTIMATED",
                    "partial": "PARTIAL"}.get(step.status, "?")
            self.echo(f"── [{i}/{len(names)}] {name:<10} {mark:<7} {step.detail}")
            if step.status == "fail":
                ok = False
                tail = step.data.get("log_tail")
                if tail:
                    self.echo("     " + "\n     ".join(tail.splitlines()[-TAIL:]))
                break
        failed = next((s.name for s in self.steps if s.status == "fail"), None)
        wall = round(time.monotonic() - started, 1)
        if self.rec is not None and any(r["source"].get("dirty") for r in self.rec.written):
            # again at the end, where it is read: the tree may also have changed mid-run
            self.echo(self.rec.dirty_warning() or "WARNING: records from this run carry "
                      "source.dirty=true")
        # a tool absent on the host is never reported as passed (README): the steps that
        # did not run in full are named on the verdict line itself
        gaps = [f"{s.name} {len(s.data['skipped'])} test(s) SKIPPED" if s.data.get("skipped")
                else f"{s.name} {s.data['gap']}" if s.data.get("gap")
                else f"{s.name} {s.status.upper() if s.status != 'skip' else 'SKIPPED'}"
                for s in self.steps if s.status in ("skip", "estimated", "partial")]
        verdict = ("PASSED" + (" WITH GAPS" if gaps else "")) if ok else \
            f"FAILED at {failed}"
        moved = framework.moved_during(start_pkg)
        if moved:
            self.echo(moved)
        elif ok and not self.only and self.record_as is None:
            # the last passing regression and the framework it passed on (asp check, next)
            from agentsparse.results.records import source

            framework.write_passed(self.root, self.through, self.point, start_pkg,
                                   source(self.root).get("commit"), self.record)
        declared = [f"{s.name} {len(s.data['expected_skips'])} test(s) skipped as declared"
                    for s in self.steps if s.data.get("expected_skips")]
        self.echo(f"REGRESS {verdict} "
                  f"({wall} s, {len(self.rec.written) if self.rec else 0} records)"
                  + (": " + ", ".join(gaps) if ok and gaps else "")
                  + (f" (expected environment gaps: {', '.join(declared)})"
                     if ok and declared else ""))
        return {
            "ok": ok, "study": self.study.name, "flavor": self.flavor, "point": self.point,
            "overrides": self.overrides, "params": self.values, "through": self.through,
            "failed_step": failed, "wall_seconds": wall, "build": str(self.build),
            "gaps": gaps,
            "steps": [s.as_dict() for s in self.steps],
            "records": [r["id"] for r in (self.rec.written if self.rec else [])],
            "role": self.role, "variant": self.variant,
            **({"recorded_as": self.record_as} if self.record_as is not None else {}),
        }

    def _recorder(self) -> Recorder:
        extra: dict[str, Any] = ({"records_to": self.records_to, "where_note": self.where_note}
                                 if self.records_to is not None else {})
        return _recorder(self.root, self.values, self.record, role=self.role,
                         variant=self.variant, as_params=self.record_as, as_note=self.as_note,
                         **extra)

    def sources(self) -> list[Path]:
        """The design's RTL sources: ``hw/rtl/*.sv`` and the harness-library modules they
        instantiate (``asp_ram_sdp``, ``asp_fifo``), which the study does not copy."""
        if self.flavor == "hls":
            from agentsparse.harness import lib

            return lib.with_library(hls.rtl_sources(self.root, self.build))
        return design_sources(self.root)

    def design_incdirs(self, srcs: list[Path]) -> list[Path]:
        """The include path: the point's headers, then the include directories of the
        vendored library cells the design uses (``agentsparse.harness.lib``)."""
        from agentsparse.harness import lib

        return [*self.incdirs, *(d for d in lib.include_dirs(srcs) if d not in self.incdirs)]

    # ── steps ───────────────────────────────────────────────────────────────────────────

    def step_function(self, name: str) -> Callable[[Step], None]:
        """The method that runs step ``name``: one table, so a step's code is found by
        its name (``asp synth`` -> ``synth_fpga`` -> :meth:`step_synth_fpga` ->
        ``flow.rtl.vivado_run`` -> ``hwtools.vivado.ooc`` -> ``hwtools.launch.vivado``;
        ``docs/tools.md``)."""
        return {
            "mirror": self.step_mirror, "golden": self.step_golden, "lint": self.step_lint,
            "sim_rtl": self.step_sim_rtl, "prove": self.step_prove, "harness": self.step_harness,
            "synth_fpga": self.step_synth_fpga, "sim_c": self.step_sim_c,
            "cosim": self.step_cosim, "seam": self.step_seam, "hls": self.step_hls,
            "stall": self.step_stall,
        }[name]

    def step_mirror(self, step: Step) -> None:
        self.values = params.mirror_check(self.root, self.flavor, self.overrides,
                                          self.gen_dir, regen=self.regen)
        self.rec = self._recorder()
        if self.flavor == "hls" and (self.root / params.HEADER["rtl"]).is_file():
            params.mirror_check(self.root, "rtl", self.overrides, self.gen_dir,
                                regen=self.regen)  # the wrapper's header
        from agentsparse.harness.operator import hls as op_hls  # the slot's own headers

        slot = (op_hls.regen_headers if self.regen else op_hls.stale_headers)(self.root)
        hdr = params.HEADER[self.flavor]
        where = hdr if not self.overrides else shown(self.gen_dir / hdr.name, self.root)
        if slot and not self.regen:
            step.status = "fail"
            step.detail = (f"slot header(s) {', '.join(slot)} stale against the operator "
                           "slot's parameters: asp regress --regen rewrites them")
            return
        step.status = "pass"
        step.detail = f"{len(self.values)} parameters; header {where}"
        follows = params.HARNESS_FOLLOWS.get(params.harness_name(self.root))
        if follows:  # the harness header, kept with the same parameters (params.py)
            hdir = self.gen_dir if self.overrides else self.root / params.HEADER["rtl"].parent
            step.detail += f" and {shown(hdir / follows[0], self.root)}"
        if slot:
            step.detail += f"; regenerated {', '.join(slot)}"
        old = params.still_per_call(self.root, self.flavor)
        if old:
            step.detail += (f"; the header still defines the per-call {', '.join(old)} (a "
                            "stage must not read them): asp regress --regen drops them")
        if self.overrides:
            step.detail += f"; overrides {self.overrides}"

    def _ensure_values(self) -> None:
        if not self.values:
            self.values = params.effective(self.root, self.overrides)
            self.rec = self._recorder()

    def step_golden(self, step: Step) -> None:
        self._ensure_values()
        env = params.run_env(self.root, self.values)
        # files taken from another study, pinned (study.toml [[depends]], flow.depends):
        # a copy or source off its pin fails the step before a test runs (no record)
        from . import depends

        try:
            deps = depends.declared(self.study.raw)
        except depends.DependsError as exc:
            step.status, step.detail = "fail", str(exc)
            return
        # at this point's values: a pinned layout file must check where the run is
        dep_found = depends.check(self.root, deps, self.values) if deps else []
        if bad := [f.text for f in dep_found if f.kind == "mismatch"]:
            step.status, step.detail = "fail", "depends: " + "; ".join(bad)
            return
        if deps:
            env[depends.ENV] = json.dumps(depends.export(self.root, deps, self.build))
        if self.role == "baseline" and self.record_as:
            # the agreement step compares a capture's policy with the candidate point(s)
            # this baseline stands for, not with the baseline's own point (bridge.md)
            env["ASP_STANDS_FOR"] = json.dumps(self.record_as)
        xml = self.build / "golden.xml"
        xml.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "pytest", "model", "-q", "-rs", "-p", "no:cacheprovider",
               f"--junitxml={xml}"]
        proc = launch.python(cmd[1:], exe=cmd[0], cwd=self.root, env=env, timeout=1800)
        log = proc.output if proc.ran else proc.why()
        passed = _count(log, "passed")
        failed = _count(log, "failed") + _count(log, "error")
        skips = junit_skips(xml, self.root)
        ok = proc.returncode == 0 and passed > 0
        tools = {"python": sys.version.split()[0]}
        rerun_note = ""
        if ok and skips:
            # a test skipped because this interpreter cannot import the policy's side runs
            # again with the injector's (site.json injector_python), when the site names one
            got = _rerun_skipped(self.root, env, skips, self.build)
            if got is not None:
                rerun_log, r_passed, r_failed, skips, version = got
                log += "\n── skipped tests again with the injector's interpreter ──\n" + rerun_log
                passed += r_passed
                failed += r_failed
                ok = r_failed == 0
                tools["injector_python"] = version
                rerun_note = (f"{r_passed} skipped test(s) passed with the injector's "
                              f"interpreter (site injector_python, Python {version})"
                              if ok else "a skipped test failed with the injector's "
                              "interpreter")
        (self.build / "golden.log").write_text(log)
        agreement = self.root / "model" / "check_agreement.py"
        note = rerun_note
        assert self.rec is not None
        if ok and agreement.is_file():
            ok, ag_note, ag_log = _agreement(agreement, self.root, env, self.build, self.rec)
            note = _join(note, ag_note)
            log = log if ok else ag_log
        metrics: dict[str, Any] = {"tests": (passed + failed + len(skips), "count"),
                                   "passed": (passed, "count")}
        skipped_text = ", ".join(f"{s['test']} ({s['reason']})" for s in skips)
        declared = expected_skips(self.study.raw)
        expected = [s for s in skips if s["test"] in declared]
        gaps = [s for s in skips if s["test"] not in declared]
        if skips:
            metrics["skipped"] = (len(skips), "count")
            tools["skipped_tests"] = json.dumps(skips)
        if expected:
            tools["expected_skips"] = json.dumps([s["test"] for s in expected])
        if deps:  # which pins the run's golden tests stood on
            tools["depends"] = ", ".join(f"{d.name}@{d.commit}" for d in deps)
        dep_gaps = [f.text for f in dep_found if f.kind == "gap"]
        dep_moved = [f.text for f in dep_found if f.kind == "moved"]
        note = _join(note, "; ".join(dep_gaps + dep_moved))
        self.rec.add(link="function", tier="model", ok=ok, metrics=metrics, tools=tools,
                     artifacts=[self.build / "golden.log"],
                     note=_join(note, "skipped: " + skipped_text if skips else ""))
        # a golden test that stayed skipped (the injector not importable here, and no
        # site injector_python ran it) checked nothing: the step is partial, a gap,
        # unless the study declares it an expected environment gap (study.toml [golden]
        # expected_skips): then it is named on the step and verdict lines, not a gap; any
        # other skip still is one
        step.status = ("partial" if gaps or dep_gaps else "pass") if ok else "fail"
        step.detail = f"{passed} passed, {failed} failed"
        if deps:  # the pins the tests stood on, checked before they ran (2026-11-27)
            step.detail += ("; pins " + ", ".join(f"{d.name}@{d.commit}" for d in deps)
                            + (" checked" if not dep_gaps else " (not all verified here)"))
            made = [h for d in deps for h in depends.layout_files(d)]
            if made:  # a kernel's layouts: the generated headers were held to the pin too
                step.detail += f", with {len(made)} generated layout header(s)"
        hint = ("" if injector_python() else
                " (no injector interpreter on this host: site.json injector_python or "
                "ASP_INJECTOR_PYTHON runs a test that needs the injector's environment)")
        if gaps:
            # a skipped test checked nothing: named on the step line and on the verdict
            step.detail += f", {len(gaps)} skipped: " + ", ".join(
                f"{s['test']} ({s['reason']})" for s in gaps) + hint
            step.data["skipped"] = gaps
        if expected:
            step.detail += (f", {len(expected)} skipped as declared in study.toml [golden] "
                            "expected_skips: " + ", ".join(
                                f"{s['test']} ({declared[s['test']] or s['reason']})"
                                for s in expected) + (hint if not gaps else ""))
            step.data["expected_skips"] = expected
        if note:
            step.detail += f"; {note}"
        # pytest exit 5: nothing collected; exit 2 with "during collection": a test file
        # that does not import (the log tail names it); exit 1: tests ran and failed (the
        # detail above says how many)
        if proc.returncode == 5 or (passed == 0 and failed == 0):
            step.detail = "no golden tests collected under model/ (test_*.py)"
        elif passed == 0 and "during collection" in log:
            step.detail = (f"{failed} error(s) collecting the golden tests under model/ (a "
                           "test file does not import; the log tail names it)")
        if not ok:
            step.data["log_tail"] = "\n".join(log.splitlines()[-30:])

    def step_lint(self, step: Step) -> None:
        if importlib.util.find_spec("agentsparse.lint") is None:
            step.status, step.detail = "skip", "agentsparse.lint not installed"
            return
        env = params.run_env(self.root, self.values)
        proc = launch.python(["-m", "agentsparse.cli", "-C", str(self.root), "lint"],
                             exe=sys.executable, cwd=self.root, env=env, timeout=600)
        log = proc.output if proc.ran else proc.why()
        (self.build / "lint.log").write_text(log)
        lines = [ln for ln in log.splitlines() if ln.strip()]
        # exit 3: lint passed but a tool it runs (Verilator, verible) is absent
        step.status = {exits.OK: "pass", exits.GAPS: "partial"}.get(proc.returncode, "fail")
        step.detail = lines[-1] if lines else f"exit {proc.returncode}"
        if step.status == "fail":
            step.data["log_tail"] = "\n".join(lines[-30:])

    def step_sim_rtl(self, step: Step) -> None:
        if self.flavor == "hls" and not hls.has_rtl_view(self.root):
            step.status, step.detail = "skip", hls.NO_WRAPPER
            return
        tools = rtl.sim_tools()
        if not tools["ok"]:
            step.status, step.detail = "skip", f"missing {tools['missing']}"
            return
        mods = rtl.testbenches(self.root, self.top)
        if self.unit is not None:  # the selected unit's own modules, the unit last
            inside = {p.stem for p in module_closure(self.root / "hw" / "rtl", self.top)}
            mods = [m for m in mods if m in inside]
        if not mods:
            step.status, step.detail = "fail", "no testbenches (tb/<module>/test_<module>.py)"
            return
        srcs = self.sources()
        from agentsparse.verify import prove

        srcs = srcs + prove.sim_sources(srcs, self.root)  # properties as live assertions
        assert self.rec is not None
        lines = []
        failed: list[str] = []
        run_seeds = getattr(self, "seeds", [])  # --seeds (a Run built without __init__: none)
        for mod in mods:
            def one(env: dict[str, str], mod: str = mod) -> dict[str, Any]:
                return rtl.run_cocotb(self.root, mod, srcs, self.incdirs, self.build,
                                      self.values, echo=self.echo, coverage=self.coverage,
                                      extra_env=env)

            r = sim_init.run_seeds(one, run_seeds) if run_seeds else one({})
            if r.get("report_error"):  # the bench's reports, not the design: no record
                failed.append(f"{mod}: {r['error']}")
                lines.append(f"{mod} report() refused")
                if not self.keep_going:
                    step.status, step.detail = "fail", failed[0]
                    return
                continue
            tp = r.get("throughput") or {}
            metrics = {"bit_exact": bool(r["ok"]), "tests": (r.get("tests", 0), "count"), **tp}
            # tests that broke on a bench error: no check failed there
            metrics.update(bench_error_metrics(r))
            if run_seeds:
                metrics["seeds"] = (len(run_seeds), "count")
            self.rec.add(link="function", tier="sim_rtl", ok=bool(r["ok"]), unit=mod,
                         metrics=metrics, tools=_sim_versions(),
                         artifacts=[self.build / "sim" / mod / "results.xml",
                                    *([Path(r["coverage"])] if r.get("coverage") else [])],
                         note=r.get("error") or "; ".join(r.get("notes", [])))
            if r.get("marks"):  # bench.mark() events, for a waveform viewer to window on
                step.data.setdefault("marks", {})[mod] = r["marks"]
            cpe = f", {tp['cycles_per_elem']} cyc/elem" if "cycles_per_elem" in tp else ""
            seeds = f" on seeds {','.join(map(str, run_seeds))}" if run_seeds else ""
            lines.append(f"{mod} {r.get('passed', 0)}/{r.get('tests', 0)}{cpe}{seeds}")
            if not r["ok"]:
                fails = "; ".join(f["test"] + ": " + f["message"][:200]
                                  for f in r.get("failures", []))
                failed.append(f"{mod}: {r.get('error') or fails}")
                step.data.setdefault("log_tails", {})[mod] = r.get("log_tail", "")
                step.data["log_tail"] = r.get("log_tail", "")
                if not self.keep_going:
                    step.status, step.detail = "fail", failed[0]
                    return
                self.echo(f"     {mod} FAILED (--keep-going: the other benches run)")
        if failed:  # --keep-going: every failing bench, in order
            step.status = "fail"
            step.detail = (f"{len(failed)} of {len(mods)} testbench(es) failed: "
                           + " | ".join(failed))
            return
        step.status, step.detail = "pass", "; ".join(lines)
        if self.coverage:
            self._coverage(step, mods, srcs)

    def _coverage(self, step: Step, mods: list[str], srcs: list[Path]) -> None:
        """Merge and report the testbenches' coverage (advisory: never fails the step)."""
        from agentsparse.verify import coverage, prove

        props = set(prove.sim_sources(srcs, self.root))
        design = {p.stem for p in srcs if p not in props}
        doc = coverage.summarize([self.build / "sim" / m / "coverage.dat" for m in mods],
                                 design, self.build / "coverage")
        if doc.get("skipped"):
            step.detail += f"; coverage not collected: {doc['error']}"
            return
        step.data["coverage"] = doc["json"]
        for line in coverage.lines(doc):
            self.echo(line)
        step.detail += f"; coverage {doc['json']}"

    def _harness_step(self) -> bool:
        from agentsparse.harness.operator import regress as op_regress

        return op_regress.planned(self.study)

    def step_harness(self, step: Step) -> None:
        """The operator kernel with the study's unit on fastsim (harness/operator/regress)."""
        from agentsparse.harness.operator import regress as op_regress

        r = op_regress.run(self.root, overrides=self.overrides, build=self.build,
                           record=self.record, labels=(self.role, self.variant))
        step.status, step.detail, step.data = r["status"], r["detail"], r["data"]
        if self.rec is not None:
            self.rec.written.extend(r.get("written") or [])

    def step_prove(self, step: Step) -> None:
        from agentsparse.verify import prove

        if getattr(self, "flavor", "rtl") == "hls" and (self.overrides
                                                        or not hls.has_rtl_view(self.root)):
            step.status = "skip"  # asp prove reads the default point's generated RTL
            step.detail = hls.NO_WRAPPER if not self.overrides else \
                "an hls point with overrides: asp prove proves the default point's RTL"
            return

        r = prove.run(self.root, overrides=self.overrides, unit=self.unit, echo=None,
                      incdirs=self.incdirs, default_timeout=PROVE_TIMEOUT,
                      recorder=getattr(self, "rec", None))
        if r.get("skipped"):  # no property file, or sby/slang absent: a gap, never a pass
            step.status, step.detail = "skip", str(r.get("error"))
            return
        c = r["counts"]
        step.data["prove"] = r["summary"]
        step.detail = (f"{c['proven']} proven, {c.get('vacuity_unchecked', 0)} vacuity "
                       f"unchecked, {c['counterexample']} counterexample, "
                       f"{c['unknown']} unknown, {c['error']} error")
        bad = [p for p in r["proofs"] if p["status"] in ("counterexample", "error")]
        if bad:
            step.status = "fail"
            step.detail += "; " + "; ".join(f"{p['module']} [{p['point']}]: {p['detail']}"
                                            for p in bad)
            return
        step.status = "partial" if r["unknown"] else "pass"
        if r["unknown"]:  # never a pass: a gap named on the verdict line (exit 3)
            step.detail += "; not proven: " + ", ".join(r["unknown"])
            step.data["gap"] = f"{len(r['unknown'])} NOT PROVEN ({', '.join(r['unknown'])})"

    def step_synth_fpga(self, step: Step) -> None:
        impl = self.through == "route_fpga"
        srcs = self.sources()
        incdirs = self.design_incdirs(srcs)
        top = self.top
        if self.flavor == "hls" and not hls.has_rtl_view(self.root):
            top = hls.module_prefix(self.top) + self.top  # no wrapper: the generated top
        unit = top if top != self.study.top else None  # records name the unit synthesized
        assert self.rec is not None
        notes = []
        y = rtl.yosys_estimate(srcs, top, incdirs)
        yosys_failed = False
        if y.get("ok"):
            u = y["utilization"]
            note = YOSYS_NOTE
            if rtl.uses_dsp_attribute(srcs):
                note += "; " + rtl.YOSYS_USE_DSP_NOTE
            rec = self.rec.add(link="cost", tier="est_fpga", estimated=True, ok=True, unit=unit,
                               metrics={"lut": u["lut"], "ff": u["ff"], "dsp": u["dsp"],
                                        "carry": (u["carry"], "count"),
                                        # as the yosys parser returns them (track A)
                                        **{k: (u[k], "count") for k in
                                           ("bram_tiles", "lut_as_memory")
                                           if u.get(k) is not None}},
                               tools=y.get("tools"), note=note, unless_same=True,
                               params_extra={"clk_mhz": self.clk_mhz})
            if rec:
                again = f" (record {rec['id'].rsplit('-', 1)[-1]})"
            elif self.rec.enabled and self.rec.repeated:
                again = (f" (same as record {self.rec.repeated[-1]['id'].rsplit('-', 1)[-1]} "
                         "on file; not recorded again)")
            else:
                again = "" if not self.rec.enabled else " (same as the record on file; " \
                    "not recorded again)"
            notes.append(f"yosys estimate LUT {u['lut']} FF {u['ff']} DSP {u['dsp']}{again}")
            self.ctx["yosys"] = y
        elif not y.get("skipped"):
            # The estimate is advisory: its failure is reported, and Vivado still runs.
            yosys_failed = True
            # advisory when Vivado follows; under --through est_fpga it is the answer
            notes.append("yosys estimate FAILED"
                         + (": " if self.through == "est_fpga" else
                            " (advisory; Vivado runs regardless): ")
                         + (y.get("error") or "yosys could not synthesize the unit"))
            step.data["yosys_log_tail"] = y.get("log_tail", "")
        if self.through == "est_fpga":  # the rung below Vivado: the estimate is the answer
            step.status = "pass" if y.get("ok") else "skip" if y.get("skipped") else "fail"
            step.detail = "; ".join(notes + (["Vivado not run (--through est_fpga)"]
                                             if y.get("ok") else
                                             ["yosys not found: no estimate"]
                                             if y.get("skipped") else []))
            return
        if not rtl.vivado_tools():
            if yosys_failed:  # nothing measured at all
                step.status = "fail"
                step.detail = "; ".join(notes + ["vivado SKIPPED (not found)"])
                return
            # an estimate stood in for synthesis: no timing verdict, so never "pass"
            step.status = "skip" if not notes else "estimated"
            step.detail = "; ".join(notes + ["vivado SKIPPED (not found): no timing verdict"])
            return
        synth_dir = self.build / "synth" / (top if len(self.units) > 1 else "")
        workdir = synth_dir / "vivado"
        (workdir / "impl_congestion.rpt").unlink(missing_ok=True)  # never a stale reading
        r = rtl.vivado_run(srcs, top, incdirs, self.clk_mhz, workdir, impl=impl,
                           fmax=self.fmax, part=self.part,  # None: the site's part
                           io=self.io, timeout=self.timeout_s)
        if self.fmax:
            self._record_fmax(r, impl, unit)
            best = r.get("best") or r.get("last") or {}
            fm = r
            r = best
            notes.append(f"fmax {fm.get('fmax_mhz')} MHz bracket {fm.get('bracket_mhz')}")
        self.ctx["vivado"] = r
        (synth_dir / "vivado_result.json").write_text(json.dumps(r, indent=2) + "\n")
        if not r.get("ok"):
            step.status = "fail"
            step.detail = f"vivado: {r.get('error') or r.get('errors')}"
            step.data["log_tail"] = r.get("log_tail", "")
            return
        tools = {"vivado": r.get("vivado_version") or "vivado"}
        clk = r.get("clk_mhz", self.clk_mhz)
        art = [workdir / "synth_utilization.rpt", workdir / "synth_timing_summary.rpt"]
        hier = rtl.write_hierarchy(r["synth"], synth_dir / "hierarchy_synth.json",
                                   tier="synth_fpga")
        at: dict[str, Any] = {"clk_mhz": clk}  # the target clock is part of a cost point
        if self.io:  # so is the I/O timing the ports were given (results.md)
            at["io_delay_ns"] = f"{self.io['input_ns']}/{self.io['output_ns']}"
        tools["io_timing"] = rtl.io_timing(self.io)  # whether and how the ports were timed
        self.rec.add(link="cost", tier="synth_fpga", estimated=False, unit=unit,
                     ok=vivado.timing_verdict(r["synth"]) != "failed",
                     metrics={**rtl.cost_metrics(r["synth"], power=False),
                              **rtl.hierarchy_metrics(r["synth"])},
                     tools=tools, artifacts=art + ([hier] if hier else []), params_extra=at,
                     note=_join(f"out-of-context at {clk} MHz on {r.get('part')}",
                                vivado.timing_note(r["synth"]), rtl.io_note(self.io),
                                rtl.shell_note(r["synth"], clk, self.harness, io=self.io,
                                               short=True)))
        notes.append(rtl.console(r["synth"], clk, "vivado synth", self.harness, self.io))
        if self.io is None:
            notes.append(rtl.io_note(None))
        from . import fitwarn  # advisory: wide LUTRAM, wide nets, share of the region

        lut = (r["synth"].get("utilization") or {}).get("lut")
        placement = fitwarn.warnings(workdir, lut=lut if isinstance(lut, int) else None,
                                     region=fitwarn.load_region_quiet(),
                                     harness=self.harness)
        if placement:
            step.data["placement_warnings"] = placement
            notes += placement
        verdict = r["synth"]
        if r.get("impl"):
            from . import fitparse  # the congestion reading: levels, overlaps, windows

            verdict = r["impl"]
            hier = rtl.write_hierarchy(r["impl"], synth_dir / "hierarchy_route.json",
                                       tier="route_fpga")
            cong = fitparse.impl_reading(workdir)
            r["impl"]["congestion"] = cong
            (synth_dir / "vivado_result.json").write_text(json.dumps(r, indent=2) + "\n")
            step.data["congestion"] = cong
            crpt = [workdir / "impl_congestion.rpt"] if (cong or {}).get("report") else []
            self.rec.add(link="cost", tier="route_fpga", estimated=False, unit=unit,
                         ok=bool(r.get("timing_met")),
                         metrics={**rtl.cost_metrics(r["impl"], power=False),
                                  **rtl.hierarchy_metrics(r["impl"]),
                                  **fitparse.impl_metrics(cong)},
                         tools=tools, artifacts=[workdir / "impl_utilization.rpt",
                                                 workdir / "impl_timing_summary.rpt"]
                         + crpt + ([hier] if hier else []), params_extra=at,
                         note=_join(f"out-of-context place and route at {clk} MHz on "
                                    f"{r.get('part')}", vivado.timing_note(r["impl"]),
                                    rtl.io_note(self.io),
                                    rtl.shell_note(r["impl"], clk, self.harness, io=self.io,
                                                   short=True),
                                    fitparse.impl_note(cong)))
            power = rtl.power_metrics(r["impl"])
            if power:  # its own record, naming the activity source (results.md)
                self.rec.add(link="cost", tier="route_fpga", estimated=False, unit=unit,
                             ok=bool(r.get("timing_met")), metrics=power, tools=tools,
                             artifacts=[workdir / "impl_power.rpt"], params_extra=at,
                             workload=rtl.POWER_WORKLOAD,
                             note=f"post-route power at {clk} MHz, Vivado vectorless "
                             "default activity")
            notes.append(rtl.console(r["impl"], clk, "vivado route", self.harness, self.io))
            if cong:
                notes.append(fitparse.impl_note(cong))
        met = vivado.timing_verdict(verdict) != "failed"
        if vivado.timing_verdict(verdict) == "n/a":
            notes.append(vivado.NO_TIMING_NOTE)
        if r.get("impl") and not r["impl"].get("route_ok"):
            met = False
            notes.append("routing incomplete")
        step.status = "pass" if met else "fail"
        step.detail = "; ".join(notes)

    def _record_fmax(self, r: dict[str, Any], impl: bool, unit: str | None = None) -> None:
        if not r.get("ok"):
            return
        assert self.rec is not None
        best = r.get("best") or {}
        # tools.clock_search marks the kind (results.md): a bracket of runs, not one run at
        # a target clock, so it carries no clk_mhz and never pairs with a measurement
        self.rec.add(link="cost", tier="route_fpga" if impl else "synth_fpga", estimated=False,
                     ok=True, metrics={"fmax_mhz": r["fmax_mhz"]}, unit=unit,
                     tools={"vivado": best.get("vivado_version") or "vivado",
                            "clock_search": "binary", "io_timing": rtl.io_timing(self.io)},
                     note=f"clock search: bracket {r['bracket_mhz']} MHz, "
                     f"bracketed={r['bracketed']}, converged={r['converged']}, "
                     f"{len(r['runs'])} runs; out-of-context; {rtl.io_note(self.io)}")

    # hls ────────────────────────────────────────────────────────────────────────────────

    def _vitis_steps(self) -> list[str]:
        """The Vitis run of the sim_c step: csim, and csynth when the run reaches the hls
        step. The co-simulation is the cosim step's own run (:meth:`step_cosim`)."""
        order = ORDER["hls"]
        upto = order.index(self.through)
        steps = ["csim"]
        if upto >= order.index("hls"):
            steps.append("csynth")
        return steps

    def step_sim_c(self, step: Step) -> None:
        self._ensure_values()  # --only sim_c: no mirror step before it
        assert self.rec is not None
        vec = self.build / "vectors"
        v = hls.gen_vectors(self.root, self.values, vec)
        if not v["ok"]:
            step.status, step.detail = "fail", v["error"]
            step.data["log_tail"] = v.get("log_tail", "")
            return
        self.ctx["cases"] = v["cases"]
        p = hls.portable(self.root, self.gen_dir, vec, self.build)
        notes = []
        if not p.get("skipped"):
            self.rec.add(link="function", tier="sim_c", ok=bool(p["ok"]),
                         metrics=hls.tb_metrics(p),
                         tools=p.get("tools"), note="portable g++ build, no vendor headers")
            if not p["ok"]:
                step.status, step.detail = "fail", f"g++: {p['error']}"
                step.data["log_tail"] = p.get("log_tail", "")
                return
            notes.append(f"g++ {p['cases']} case(s) bit-exact")
        vit = hls.vitis(self.root, self.study.top, self.gen_dir, vec, self.build,
                        self._vitis_steps(), self.clk_mhz, self.part)
        self.ctx["vitis"] = vit
        if vit.get("skipped"):
            step.status = "partial" if notes else "skip"  # g++ ran; Vitis csim did not
            step.detail = "; ".join(notes + ["Vitis HLS SKIPPED (not found)"])
            return
        cs = vit.get("csim") or {}
        self.rec.add(link="function", tier="sim_c", ok=bool(cs.get("ok")),
                     metrics=hls.tb_metrics(cs),
                     tools=vit.get("tools"), artifacts=[vit["log"]], note="Vitis csim")
        if not cs.get("ok"):
            step.status = "fail"
            step.detail = f"Vitis csim: {vit.get('errors') or 'no TB PASS'}"
            step.data["log_tail"] = vit.get("log_tail", "")
            return
        notes.append(f"Vitis csim {cs.get('cases')} case(s) bit-exact")
        step.status, step.detail = "pass", "; ".join(notes)

    def _hls_synth(self, step: Step) -> None:
        vit = self.ctx.get("vitis") or {}
        if vit.get("skipped") or not vit:
            step.status, step.detail = "skip", "Vitis HLS not available"
            return
        cs = vit.get("csynth") or {}
        if not cs.get("ok"):
            step.status = "fail"
            step.detail = f"csynth: {cs.get('error') or vit.get('errors')}"
            step.data["log_tail"] = vit.get("log_tail", "")
            return
        odd: list[str] = []
        m = hls.csynth_metrics(cs, self.clk_mhz, odd)
        met = (m.get("est_wns_ns") or (0,))[0] >= 0
        assert self.rec is not None
        sol = self.build / "hls" / f"proj_{self.study.top}" / "sol" / "syn" / "report"
        loops = ", ".join(f"{lp['loop']} II={lp['achieved_II']}" for lp in cs.get("loops", []))
        undef = "; ".join([x for x in [hls.latency_undefined(cs)] if x]
                          + [f"WARNING {w}" for w in odd])
        # its own tier (est_hls): the Vivado run of the same point is synth_fpga's record
        self.rec.add(link="cost", tier="est_hls", estimated=True, ok=met, metrics=m,
                     tools=vit.get("tools"), artifacts=[sol / f"{self.study.top}_csynth.xml"],
                     params_extra={"clk_mhz": self.clk_mhz},
                     note=f"Vitis csynth estimate at {self.clk_mhz} MHz; portable_rtl="
                     f"{cs.get('portable_rtl')}; {loops}" + (f"; {undef}" if undef else ""))
        self.ctx["csynth"] = cs
        hls.write_result(self.build, {"tool": "vitis_hls", "top": self.study.top, **cs,
                                      "cosim": vit.get("cosim")})
        r = cs.get("resources") or {}
        step.status = "pass" if met else "fail"
        step.detail = (f"csynth: LUT {r.get('LUT')} FF {r.get('FF')} DSP {r.get('DSP')} "
                       f"BRAM18 {r.get('BRAM_18K')} URAM {r.get('URAM')}; est. clock "
                       f"{cs.get('estimated_clock_ns')} ns (target {cs.get('target_clock_ns')}); "
                       "latency at the trip-count maximum "
                       f"{(m.get('latency_max_cycles') or ('?',))[0]} "
                       f"cycles; {loops or 'no loops'}")
        if undef:
            step.detail += "; " + undef
        if cs.get("vendor_ip_tcl"):
            step.detail += f"; vendor IP: {cs['vendor_ip_tcl']}"
        if cs.get("missed_bursts"):
            step.detail += "; " + hls.burst_note(cs.get("bursts"))
        if not met:
            step.detail += "; estimated clock exceeds the target"

    def step_hls(self, step: Step) -> None:
        """csynth's record, then the generated RTL exported (``flow.hls.export_rtl``) and
        linted; every later record of this run says the RTL is generated."""
        self._hls_synth(step)
        if step.status != "pass":
            return
        cs = self.ctx.get("csynth") or {}
        part = self.part or load_site().get("part") or ""
        m = hls.export_rtl(self.root, self.study.top, self.build, self.gen_dir, part,
                           self.clk_mhz, cs.get("tool_version"))
        assert self.rec is not None
        self.rec.tools.update(hls.record_tools(m))
        lint = hls.lint_generated(self.root, self.build, self.incdirs)
        (self.build / "hls" / "lint_generated.json").write_text(json.dumps(lint, indent=2))
        step.data["generated"] = {"dir": str(hls.rtl_dir(self.build)), "module": m["module"],
                                  "lint": lint}
        step.detail = (f"{step.detail}; RTL {m['module']} ({len(m['files'])} files) in "
                       f"{shown(hls.rtl_dir(self.build), self.root)}")
        if lint.get("skipped"):
            step.status, step.detail = "partial", step.detail + "; lint SKIPPED: " + \
                lint["error"]
        elif not lint["ok"]:
            step.status = "fail"
            step.detail += f"; lint: {len(lint['violations'])} finding(s)"
            step.data["log_tail"] = "\n".join(lint["violations"][:30])
        else:
            step.detail += (f"; lint clean (generated: semantic checks; "
                            f"{', '.join(lint['checked']['wrapper']) or 'no wrapper'}: "
                            "every rule)")

    def step_stall(self, step: Step) -> None:
        """The stall check of the generated RTL at this point (``harness.stall.step``), one
        record: ``ok`` false on a deadlock, a timeout or a stream mismatch."""
        from agentsparse.harness.stall import step as stall_step
        from agentsparse.harness.stall.ports import StallError

        self._ensure_values()
        vit = self.ctx.get("vitis") or {}
        if vit.get("skipped"):
            step.status, step.detail = "skip", "Vitis HLS not available: no generated RTL"
            return
        part = self.part or load_site().get("part") or None
        try:
            m = hls.check_generated(self.root, self.study.top, self.build, self.gen_dir,
                                    part, self.clk_mhz)
        except hls.GeneratedRtlError as exc:
            step.status, step.detail = "fail", str(exc)
            return
        assert self.rec is not None
        self.rec.tools.update(hls.record_tools(m))
        vec = self.build / "vectors"
        if not (vec / "stall").is_dir() and not self.ctx.get("cases"):
            step.status = "skip"  # the C testbench did not run here (sim_c skipped)
            step.detail = "no stall vectors: the C testbench has not run at this point"
            return
        try:
            r = stall_step.check_point(self.root, hls.rtl_dir(self.build), m["module"], vec,
                                       self.build / "stall", self.stall or {})
        except FileNotFoundError as exc:  # Verilator absent: a gap, never a pass
            step.status, step.detail = "skip", f"verilator not found: {exc}"
            return
        except StallError as exc:
            step.status, step.detail = "fail", f"the stall check could not run: {exc}"
            return
        self.rec.add(link="function", tier="sim_rtl", ok=r["ok"], metrics=r["metrics"],
                     tools=r["tools"], artifacts=r["artifacts"], note=r["note"],
                     harness=stall_step.HARNESS)
        step.data["stall"] = r["cases"]
        runs, cases = r["metrics"]["runs"][0], r["metrics"]["vectors"][0]
        if r["ok"]:
            step.status = "pass"
            step.detail = (f"{cases} case(s), {runs} runs, no deadlock, every output word "
                           f"as the C testbench's; {shown(self.build / 'stall', self.root)}")
        else:
            step.status = "fail"
            step.detail = f"{r['note']}; reports in {shown(self.build / 'stall', self.root)}"

    def step_cosim(self, step: Step) -> None:
        """Vitis co-simulation of the point csynth synthesized (``flow.hls.cosim``), under
        the progress watchdog (``flow.cosim_watch``): a run that stops making progress is
        ended and recorded as failed, with the watchdog's verdict."""
        from . import cosim_watch

        vit = self.ctx.get("vitis") or {}
        if vit.get("skipped") or not vit:
            step.status, step.detail = "skip", "Vitis HLS not available"
            return
        cs = self.ctx.get("csynth") or {}
        latency = (cs.get("latency_cycles") or {}).get("worst")
        silence_s, timeout, source = cosim_watch.settings(self.study.raw.get("cosim"), latency)
        res = hls.cosim(self.root, self.study.top, self.gen_dir, self.build / "vectors",
                        self.build, self.clk_mhz, self.part, silence_s=silence_s,
                        timeout=timeout, echo=self.echo)
        if res.get("skipped"):
            step.status, step.detail = "skip", "Vitis HLS not available"
            return
        co = res.get("cosim") or {"ok": False, "error": res.get("error")}
        wd = res.get("watchdog") or {}
        cases = self.ctx.get("cases") or []
        n_max = max((c.get("n", 0) for c in cases), default=0)
        # bit_exact only when Vitis compared the outputs (its report has a status): a run
        # stopped or timed out compared nothing, so the metric is left out
        metrics: dict[str, Any] = {"vectors": len(cases)}
        if "latency_max" in co:  # a parsed report row
            metrics["bit_exact"] = bool(co.get("ok"))
        note = "Vitis cosim (Verilog)"
        if co.get("latency_max") is not None:
            metrics["cycles"] = co["latency_max"]
            metrics["latency_cycles"] = co.get("latency_min")
            for k in ("min", "avg", "max"):  # per call, over every call the testbench made
                if isinstance(co.get(f"latency_{k}"), int | float):
                    metrics[f"latency_{k}_cycles"] = (co[f"latency_{k}"], "cycles")
            if n_max:
                metrics["cycles_per_elem"] = round(co["latency_max"] / n_max, 4)
                note += (f"; cycles = worst call latency, cycles_per_elem = that / the largest "
                         f"case's n ({n_max})")
        if wd:
            metrics["watchdog_fired"] = bool(wd.get("fired"))
            metrics["watchdog_s"] = (wd.get("silence_s"), "s")
            if wd.get("calls") is not None:
                metrics["calls"] = (wd["calls"], "count")
                metrics["calls_done"] = (wd.get("calls_done", 0), "count")
            note += (f"; watchdog {wd.get('silence_s'):g} s ({source})"
                     if wd.get("silence_s") else "; no watchdog (study.toml [cosim] "
                     "watchdog_s = 0)")
            if wd.get("fired"):
                note += f"; WATCHDOG FIRED: {wd.get('reason')}"
        assert self.rec is not None
        self.rec.add(link="function", tier="cosim", ok=bool(res.get("ok")), metrics=metrics,
                     tools=res.get("tools") or vit.get("tools"),
                     artifacts=[res["log"]] if res.get("log") else [], note=note)
        hls.write_result(self.build, {"tool": "vitis_hls", "top": self.study.top,
                                      **cs, "cosim": co, "watchdog": wd})
        step.data["watchdog"] = wd
        step.status = "pass" if res.get("ok") else "fail"
        step.detail = (f"cosim {co.get('status')}: {co.get('latency_min')}..{co.get('latency_max')}"
                       f" cycles per call over {len(cases)} case(s)")
        if "cycles_per_elem" in metrics:
            step.detail += f"; {metrics['cycles_per_elem']} cyc/elem"
        if wd.get("silence_s"):
            step.detail += f"; watchdog {wd['silence_s']:g} s"
        if not res.get("ok"):
            step.detail = (wd["reason"] if wd.get("fired")
                           else f"cosim: {co.get('error') or co.get('status')}")
            step.data["log_tail"] = res.get("log_tail", "")

    # seam ───────────────────────────────────────────────────────────────────────────────

    def step_seam(self, step: Step) -> None:
        seam = self.study.seam or {}
        manifest = self.root / seam.get("manifest", "model/arch.json")
        slot = seam.get("slot")
        a = arch.load(manifest)
        if not slot:
            raise ValueError(f"[seam] needs slot = one of {list(a.get('slots', {}))}")
        result = self.ctx.get("vivado") if self.flavor == "rtl" else self.ctx.get("csynth")
        srcs = self.sources() if self.flavor == "rtl" else hls.design_sources(self.root)
        iface = arch.check_interface(a, slot, self.flavor, srcs)
        out: dict[str, Any] = {"manifest": str(manifest), "slot": slot, "interface": iface}
        if not result or not result.get("ok", True):
            out["budget"] = {"skipped": True, "detail": "no synthesis result (tool absent)"}
            verdict: dict[str, Any] = {"ok": True}
        else:
            verdict = arch.check(result, a, slot)
            out["budget"] = verdict
        (self.build / "seam_check.json").write_text(json.dumps(out, indent=2) + "\n")
        ok = bool(verdict.get("ok")) and iface["ok"] is not False
        step.status = "pass" if ok else "fail"
        res = verdict.get("resources") or {}
        used = ", ".join(f"{k} {v['used']}/{v['budget']}" for k, v in res.items()
                         if v.get("used") is not None)
        step.detail = (f"slot {a.get('name')}/{slot}: {iface['detail']}; "
                       f"{verdict.get('basis', 'budget skipped')}: {used or '-'}; "
                       f"{'CONFORMS' if ok else 'DOES NOT CONFORM'}")


# ── bridge hook (agentsparse.bridge): replay workload and the agreement step ─────────────


def _recorder(root: Path, values: dict[str, Any], enabled: bool, **labels: Any) -> Recorder:
    """A replay run (``--replay`` / ``ASP_REPLAY``) names the capture as the workload of
    its function records; otherwise the plain recorder."""
    from agentsparse.bridge import replay

    return replay.recorder(root, values, enabled=enabled, **labels)


def _agreement(script: Path, root: Path, env: dict[str, str], build: Path,
               rec: Recorder) -> tuple[bool, str, str]:
    """Run ``model/check_agreement.py`` with the replayed capture; record its outcome."""
    from agentsparse.bridge import agreement

    return agreement.run_script(script, root, env, build, rec)


# ── end bridge hook ─────────────────────────────────────────────────────────────────────


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def study_units(st: study_mod.Study) -> list[str]:
    """The units of study ``st``, in order: ``[study] units`` when set (a study with two
    top-level units, such as the two calls of one operator; its top must be one of
    them), else ``[study] top``."""
    raw = (st.raw.get("study") or {}).get("units")
    if raw is None:
        return [st.top]
    if not isinstance(raw, list) or not raw or not all(isinstance(u, str) for u in raw):
        raise FlowError(f"[study] units = {raw!r}: a non-empty list of module names")
    if st.top not in raw:
        raise FlowError(f"[study] top = {st.top!r} is not in [study] units = {raw}")
    return list(dict.fromkeys(raw))


# what follows a module's name where it is instantiated: a parameter list, or an instance
# name with optional array dimensions (`leaf u_l [3:0] (` was missed before 2026-11-27)
INSTANCE_TAIL = r"\s*(?:#|[A-Za-z_]\w*\s*(?:\[[^\]]*\]\s*)*\()"


def module_closure(rtl_dir: Path, top: str) -> list[Path]:
    """``<rtl_dir>/<top>.sv`` and every ``<rtl_dir>/<m>.sv`` it instantiates, directly or
    through another (one module per file, named after it), children first; modules the
    top never instantiates are left out."""
    files = {p.stem: p for p in sorted(Path(rtl_dir).glob("*.sv"))}
    if top not in files:
        raise FileNotFoundError(Path(rtl_dir) / f"{top}.sv")
    texts = {m: _COMMENT.sub(" ", p.read_text(errors="replace")) for m, p in files.items()}
    pats = {m: re.compile(rf"\b{re.escape(m)}\b{INSTANCE_TAIL}") for m in files}
    order: list[str] = []
    seen: set[str] = set()

    def visit(m: str) -> None:
        seen.add(m)
        for child in files:
            if child not in seen and child != m and pats[child].search(texts[m]):
                visit(child)
        order.append(m)

    visit(top)
    return [files[m] for m in order]


def unit_sources(root: Path, unit: str, listed: list[str] | tuple[str, ...] = ()) -> list[Path]:
    """The RTL a harness places for the study unit ``unit``: the ``[harness] sources`` it
    lists (``listed``, relative to ``root``), then ``hw/rtl/<unit>.sv`` and every
    ``hw/rtl/<m>.sv`` it instantiates (:func:`module_closure`, the rule the operator harness
    uses: ``harness.operator.units.from_study``). Siblings the unit never instantiates stay
    out (Vivado's packager refuses modules outside the hierarchy; a study with two units
    gives each its own list). A module in a file not named after it, or outside
    ``hw/rtl``, is one ``[harness] sources`` lists; a listed file is authoritative for the
    modules it defines (``hw/rtl/<m>.sv`` of a module it defines is left out). The harness
    library cells are added by the harness's own build, as for every design."""
    root = Path(root)
    out = [root / s for s in listed]
    defined = {m for p in out if p.is_file()
               for m in _MODULE_DEF.findall(_COMMENT.sub(" ", p.read_text(errors="replace")))}
    try:
        closure = module_closure(root / "hw" / "rtl", unit)
    except FileNotFoundError:  # no hw/rtl/<unit>.sv: the listed sources only
        closure = []
    return out + [p for p in closure if p not in out and p.stem not in defined]


_MODULE_DEF = re.compile(r"\bmodule\s+(?:automatic\s+|static\s+)?([A-Za-z_]\w*)")
MISSING_MODULE = "Cannot find file containing module"


def missing_module_hint(log: str) -> str:
    """For a harness simulation whose log shows Verilator's MODMISSING: which files the
    harness took for the unit (:func:`unit_sources`) and how to add one. "" otherwise."""
    if MISSING_MODULE not in (log or ""):
        return ""
    return ("hint: a module the unit instantiates is in none of its sources. The harness "
            "takes hw/rtl/<unit>.sv and the hw/rtl/<module>.sv files it instantiates (one "
            "module per file, named after it), plus [harness] sources in study.toml, which "
            "lists any other file (a listed file is used for the modules it defines); or "
            "pass --src FILE.")


def design_sources(root: Path) -> list[Path]:
    """RTL sources of the study at ``root`` with the harness-library modules they
    instantiate. The one place the flow assembles a design's source list; ``asp gls``,
    ``asp mutate`` and ``asp equiv`` call it too."""
    from agentsparse.harness import lib

    try:
        flavor = study_mod.load(root).flavor
    except study_mod.StudyError:  # a directory of RTL that is not a study
        flavor = "rtl"
    if flavor == "hls":  # the wrapper and the generated RTL
        return lib.with_library(hls.rtl_sources(Path(root)))
    return lib.with_library(rtl.sources(root))


def _join(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


def _fmt_params(p: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items())


def junit_skips(xml: Path, root: Path) -> list[dict[str, str]]:
    """``[{"test": node id, "reason": ...}]`` for every skipped test in a pytest JUnit XML
    report (empty when the report is missing or unreadable)."""
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(xml)
    except (OSError, ET.ParseError):
        return []
    out: list[dict[str, str]] = []
    for case in tree.iter("testcase"):
        sk = case.find("skipped")
        if sk is None:
            continue
        reason = " ".join((sk.get("message") or sk.text or "").split())
        out.append({"test": _nodeid(root, case.get("classname", ""), case.get("name", "")),
                    "reason": reason})
    return out


def _nodeid(root: Path, classname: str, name: str) -> str:
    """pytest's node id from a JUnit ``classname`` (``model.test_x.TestY``) and ``name``:
    the longest dotted prefix that is a file under ``root`` becomes its path."""
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        rel = Path(*parts[:i]).with_suffix(".py")
        if (root / rel).is_file():
            return "::".join([rel.as_posix(), *parts[i:], name])
    return "::".join(p for p in (classname, name) if p)


def shown(path: Path, root: Path) -> str:
    """``path`` for a step line: relative to the study when inside it, else absolute (a
    ``[build] dir`` outside the study, study.md "Build directory")."""
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def expected_skips(raw: dict[str, Any]) -> dict[str, str]:
    """``[golden] expected_skips`` of study.toml: golden tests (pytest node ids) a host
    without the injector's environment cannot run, each with why (``{id: why}``, or a
    list of ids). They are not a gap of the verdict; every other skip is."""
    got = (raw.get("golden") or {}).get("expected_skips") or {}
    if isinstance(got, list):
        return {str(k): "" for k in got}
    return {str(k): str(v) for k, v in got.items()} if isinstance(got, dict) else {}


def injector_python() -> str | None:
    """The interpreter of the injector's environment (``$ASP_INJECTOR_PYTHON``, else
    site.json ``injector_python``), or None. A golden test the study's interpreter skips
    (it cannot import the policy's side) runs again with it (bridge.md)."""
    import os

    from agentsparse.hwtools.site import load_site

    path = os.environ.get("ASP_INJECTOR_PYTHON") or load_site().get("injector_python")
    return str(Path(str(path)).expanduser()) if path else None


def _rerun_skipped(root: Path, env: dict[str, str], skips: list[dict[str, str]],
                   build: Path) -> tuple[str, int, int, list[dict[str, str]], str] | None:
    """Run the skipped golden tests with :func:`injector_python`: (log, passed, failed,
    still skipped, its Python version), or None when no injector interpreter is set or it
    cannot start. The package root stays on ``PYTHONPATH`` (``model/config.py`` imports
    ``agentsparse.flow.params``)."""
    exe = injector_python()
    if not exe or not Path(exe).is_file():
        return None
    xml = build / "golden-injector.xml"
    xml.unlink(missing_ok=True)
    ids = [s["test"] for s in skips if "::" in s["test"]]
    if not ids:
        return None
    ver = launch.python(["-c", "import sys; print(sys.version.split()[0])"], exe=exe,
                        timeout=60, env=dict(os.environ)).stdout.strip()
    proc = launch.python(["-m", "pytest", *ids, "-q", "-rs", "-p", "no:cacheprovider",
                          f"--junitxml={xml}"], exe=exe, cwd=root, env=env, timeout=1800)
    if not proc.ran:
        return None
    log = proc.stdout + proc.stderr
    passed = _count(log, "passed")
    failed = _count(log, "failed") + _count(log, "error")
    if proc.returncode not in (0, 1) and not (passed or failed):
        return None  # pytest absent there, or a usage error: nothing ran
    return log, passed, failed, junit_skips(xml, root), ver or "?"


def _count(log: str, word: str) -> int:
    m = re.findall(rf"(\d+) {word}", log)
    return int(m[-1]) if m else 0


_SIM_VERSIONS: dict[str, str] = {}


def _sim_versions() -> dict[str, str]:
    if not _SIM_VERSIONS:
        from agentsparse.hwtools import sim

        _SIM_VERSIONS.update({k: v for k, v in sim.provenance().items() if v})
    return _SIM_VERSIONS

