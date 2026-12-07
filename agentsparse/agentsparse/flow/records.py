"""Recording: every number the flow produces becomes a record (contract ``results.md``).

A thin adapter over :mod:`agentsparse.results` so the steps state only what they measured:
the link, tier, metrics and tools. The study fields, source commit and id are filled by
``results.record``; ``results.append`` validates and appends under a file lock, so sweep
points running in parallel can share one ``results/records.jsonl``.

**Labels.** ``role`` and ``variant`` of every record a command writes come from the
command line (``--role``, ``--variant``; :func:`add_label_args`), carried to child
processes in ``ASP_ROLE`` / ``ASP_VARIANT`` so a sweep point, a golden test or a
verification run labels its records the same way.

**Recorded for other params.** A baseline declared as a point of the same unit
(``study.toml [baseline] params``) runs at its own parameters but is recorded with the
candidate's (``as_params``), so ``vs_baseline`` pairs it: one run, one record per
candidate parameter set it stands for, each saying in its note where it really ran.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

ENV_ROLE = "ASP_ROLE"
ENV_VARIANT = "ASP_VARIANT"
ROLES = ("candidate", "baseline")


class LabelError(ValueError):
    """A role or variant label is invalid."""


def add_label_args(p: argparse.ArgumentParser) -> None:
    """``--variant LABEL`` and ``--role candidate|baseline`` on a record-writing command."""
    p.add_argument("--variant", metavar="LABEL",
                   help="label every record with this design variant (also ASP_VARIANT)")
    p.add_argument("--role", choices=ROLES,
                   help="role of every record: candidate (default) or baseline (also "
                   "ASP_ROLE); with study.toml [baseline] params, baseline runs the "
                   "baseline point and records it with this point's parameters")


def apply_label_args(args: argparse.Namespace) -> None:
    """Export ``--role`` / ``--variant`` to the environment, where every recorder of this
    process and its children reads them."""
    if getattr(args, "role", None):
        os.environ[ENV_ROLE] = args.role
    if getattr(args, "variant", None) is not None:
        os.environ[ENV_VARIANT] = args.variant


def labels(environ: dict[str, str] | None = None) -> tuple[str, str | None]:
    """``(role, variant)`` from the environment (default ``("candidate", None)``)."""
    env = os.environ if environ is None else environ
    role = env.get(ENV_ROLE, "").strip() or "candidate"
    if role not in ROLES:
        raise LabelError(f"{ENV_ROLE}={role!r}: expected one of {ROLES}")
    variant = env.get(ENV_VARIANT)
    return role, (variant.strip() or None) if variant is not None else None


class RolePoint(NamedTuple):
    """Where a command runs for its role, and how it records (:func:`role_point`)."""
    overrides: dict[str, Any]
    as_params: list[dict[str, Any]] | None
    as_note: str
    variant: str | None


def role_point(root: Path | str | None, overrides: dict[str, Any] | None,
               baseline_set: dict[str, Any] | None = None) -> RolePoint:
    """``--role baseline`` as every record-writing command means it (2026-11-29: ``asp
    prove`` and ``asp mutate`` ran the candidate's point and labelled it baseline, while
    ``asp regress`` and ``asp asic`` ran the baseline): with ``study.toml [baseline]
    params`` (or ``baseline_set``), run at the baseline's values
    (:func:`agentsparse.flow.params.baseline_overrides`) and record with the candidate
    point's parameters, so the records pair, with the declared variant unless one is given.
    Any other role, or no declared baseline point: the point as given."""
    from agentsparse import study as study_mod

    from . import params as flow_params

    overrides = dict(overrides or {})
    role, variant = labels()
    if role != "baseline":
        return RolePoint(overrides, None, "", variant)
    st = study_mod.load(root)
    bparams = dict(baseline_set) if baseline_set is not None else st.baseline_params
    if not bparams:
        return RolePoint(overrides, None, "", variant)
    try:
        candidate = flow_params.effective(st.root, overrides)
        run_at = flow_params.baseline_overrides(overrides, bparams, candidate)
    except flow_params.ParamError as exc:
        raise study_mod.StudyError(str(exc)) from exc
    note = ("baseline: this unit at " + ", ".join(f"{k}={v}" for k, v in bparams.items())
            + f" (study.toml [baseline]), run at {flow_params.point_name(run_at)}; recorded "
            "with the candidate point's parameters")
    return RolePoint(run_at, [candidate], note,
                     variant if variant is not None else st.baseline.get("variant"))


def recorder_kw(point: RolePoint | None) -> dict[str, Any]:
    """:class:`Recorder` keywords for a :func:`role_point` (none for the point as given)."""
    if point is None or not point.as_params:
        return {}
    return {"as_params": point.as_params, "as_note": point.as_note, "variant": point.variant}


class Recorder:
    """Builds and appends records for one regress run (one design point).

    ``role`` / ``variant`` default to the command-line labels (:func:`labels`).
    ``as_params``: record every measurement once per parameter set in it, instead of with
    ``params`` (a baseline recorded for the candidates it stands for); ``as_note`` says so
    in each record. ``records_to``: the study whose records file receives them, when the
    run is in another checkout of it (``asp synth --rev``: an older revision's worktree;
    the source stays the checkout's); ``where_note`` is appended to every note then."""

    def __init__(self, root: Path, params: dict[str, Any], *, enabled: bool = True,
                 variant: str | None = None, role: str | None = None,
                 as_params: list[dict[str, Any]] | None = None, as_note: str = "",
                 records_to: Path | None = None, where_note: str = "") -> None:
        env_role, env_variant = labels()
        self.root = root
        self.params = params
        self.enabled = enabled
        self.variant = variant if variant is not None else env_variant
        self.role = role or env_role
        if self.role not in ROLES:
            raise LabelError(f"role {self.role!r}: expected one of {ROLES}")
        self.as_params = as_params
        self.as_note = as_note
        self.target = Path(records_to) if records_to is not None else root
        self.where_note = where_note
        self.written: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []  # add(unless_same=True) repeats not written
        self.repeated: list[dict[str, Any]] = []  # the records on file those repeat
        # tools every later record carries too (the generated RTL's origin, flow.hls)
        self.tools: dict[str, str] = {}
        # The tree as the run began: a record is dirty if the tree was modified then, not
        # only when the record is written (results.records.during).
        self.start_source: dict[str, Any] | None = None
        if enabled and root is not None:
            from agentsparse.results.records import source

            self.start_source = source(root)

    def dirty_warning(self) -> str:
        """The warning to print when this run's records carry ``source.dirty: true``
        (``""`` when they do not, or nothing is recorded)."""
        if not self.enabled or self.root is None:
            return ""
        from agentsparse.results.records import dirty_warning

        return dirty_warning(self.root, self.start_source)

    def workload(self, link: str) -> str | None:
        """The ``workload`` of a record of ``link`` (none for plain runs)."""
        return None

    def extra_note(self, link: str) -> str:
        """Text appended to the note of a record of ``link``."""
        return ""

    def add(self, *, link: str, tier: str, metrics: dict[str, Any], ok: bool,
            tools: dict[str, Any] | None = None, unit: str | None = None,
            estimated: bool | None = None, artifacts: list[str | Path] | None = None,
            note: str | None = None, unless_same: bool = False,
            params_extra: dict[str, Any] | None = None,
            workload: str | None = None, harness: str | None = None
            ) -> dict[str, Any] | None:
        """Append one record per parameter set. ``unless_same``: skip a record that only
        repeats one already in the file (same measurement, same values, same clean commit),
        for deterministic estimates that every ``asp synth`` would otherwise re-append.
        ``params_extra`` is merged into every parameter set (the target clock of a cost
        record, ``clk_mhz``); ``workload`` replaces :meth:`workload` (the activity source
        of a power record, ``default-activity``); ``harness`` replaces the study's
        ``[harness] name`` (the stall check's records, ``stall``)."""
        from agentsparse import results
        from agentsparse.results.records import during

        if not self.enabled:
            # Not written, but checked as the recording run would check it, so --no-record
            # fails here rather than halfway through the committed run that follows.
            self._check(link=link, tier=tier, metrics=metrics, ok=ok, tools=tools,
                        unit=unit, estimated=estimated, artifacts=artifacts, note=note,
                        params_extra=params_extra, workload=workload, harness=harness)
            return None

        clean = {k: v for k, v in metrics.items() if _value(v) is not None}
        text = "; ".join(s for s in (note, self.extra_note(link), self.as_note,
                                     self.where_note) if s)
        first = None
        existing = _existing(self.target) if unless_same else []
        fresh = _Fresh(self.target, existing) if unless_same else None
        for params in self.as_params or [self.params]:
            if params_extra:
                params = {**params, **params_extra}
            rec = results.record(
                self.root, link=link, tier=tier, metrics=clean, ok=ok,
                tools={k: str(v) for k, v in {**self.tools, **(tools or {})}.items() if v},
                params=params, variant=self.variant, role=self.role, unit=unit,
                estimated=estimated,
                workload=workload if workload is not None else self.workload(link),
                artifacts=[_rel(self.target, a) for a in artifacts or []], note=text or None,
                harness=harness,
            )
            rec["source"] = during(self.start_source, rec["source"], self.root)
            same = next((old for old in existing if _repeats(rec, old, fresh)), None) \
                if unless_same else None
            if same is not None:
                self.skipped.append(rec)
                self.repeated.append(same)
                continue
            results.append(self.target, rec)
            self.written.append(rec)
            first = first or rec
        if fresh is not None:
            fresh.close()
        return first


    def _check(self, *, link: str, tier: str, metrics: dict[str, Any], ok: bool,
               tools: dict[str, Any] | None, unit: str | None, estimated: bool | None,
               artifacts: list[str | Path] | None, note: str | None,
               params_extra: dict[str, Any] | None, workload: str | None,
               harness: str | None = None) -> None:
        """Raise ``RecordError`` for what :meth:`add` would refuse to append."""
        from agentsparse import results
        from agentsparse.results import conventions
        from agentsparse.results.records import _metric

        clean = {k: v for k, v in metrics.items() if _value(v) is not None}
        for k, v in clean.items():
            _metric(k, v)  # a unit is given or known
        if self.root is None:
            return
        params = {**(self.as_params or [self.params])[0], **(params_extra or {})}
        rec = results.record(
            self.root, link=link, tier=tier, metrics=clean, ok=ok,
            tools={k: str(v) for k, v in {**self.tools, **(tools or {})}.items() if v},
            params=params,
            variant=self.variant, role=self.role, unit=unit, estimated=estimated,
            workload=workload if workload is not None else self.workload(link),
            artifacts=[_rel(self.root, a) for a in artifacts or []], note=note or None,
            harness=harness)
        broken = conventions.problems(rec)
        if broken:
            raise results.RecordError(broken, f"record of {link}/{tier} (--no-record)")


_SAME_FIELDS = ("link", "tier", "unit", "role", "variant", "harness", "workload", "params",
                "ok", "estimated", "tools")


def _existing(root: Path) -> list[dict[str, Any]]:
    """The study's active records a new one may repeat: the flow's own, not the card
    runs of other designs (``harness = foreign``, ``dossier.evidence.is_foreign``) nor
    sequencer program runs (``is_program_run``)."""
    from agentsparse import results
    from agentsparse.dossier.evidence import is_call_path_run, is_foreign

    try:  # nor scenario runs (bridge.scenario): is_call_path_run is either
        return [r for r in results.active(results.load(root))
                if not is_foreign(r) and not is_call_path_run(r)]
    except (OSError, ValueError):
        return []


def _repeats(new: dict[str, Any], old: dict[str, Any],
             fresh: Callable[[dict[str, Any]], bool] | None = None) -> bool:
    """``new`` measures what ``old`` did, with the same values, on the same clean commit,
    or on another clean commit when nothing ``old`` consumed changed since its own
    (``fresh``: not stale, dossier.staleness; 2026-11-27: a timed synthesis re-recorded the
    yosys estimate an untimed one had recorded a commit earlier, records committed in
    between)."""
    src_new, src_old = new.get("source") or {}, old.get("source") or {}
    if not src_new.get("commit") or src_new.get("dirty") or src_old.get("dirty"):
        return False
    if src_new.get("commit") != src_old.get("commit") and not (
            src_old.get("commit") and fresh is not None and _same_measure(new, old)
            and fresh(old)):
        return False
    if any(new.get(k) != old.get(k) for k in _SAME_FIELDS):
        return False
    values = lambda r: {k: _value(m) for k, m in r.get("metrics", {}).items()}  # noqa: E731
    return values(new) == values(old)


def _same_measure(new: dict[str, Any], old: dict[str, Any]) -> bool:
    values = lambda r: {k: _value(m) for k, m in r.get("metrics", {}).items()}  # noqa: E731
    return all(new.get(k) == old.get(k) for k in _SAME_FIELDS) and values(new) == values(old)


class _Fresh:
    """Whether a record on file still describes the study as it is (nothing it consumed
    changed since its commit; ``dossier.staleness.Checker``), asked only of a record that
    repeats a new one value for value; the checker opens on the first question."""

    def __init__(self, root: Path, existing: list[dict[str, Any]]) -> None:
        self.root, self.existing, self.check = Path(root), existing, None

    def __call__(self, rec: dict[str, Any]) -> bool:
        try:
            if self.check is None:
                from agentsparse.dossier import staleness

                self.check = staleness.Checker(self.root, self.existing)
            f = self.check.check(rec)
            return not (f.stale or f.unknown)
        except Exception:  # noqa: BLE001 - cannot tell: record it again
            return False

    def close(self) -> None:
        if self.check is not None:
            self.check.close()


def _value(v: Any) -> Any:
    if isinstance(v, dict):
        return v.get("value")
    if isinstance(v, tuple):
        return v[0]
    return v


def _rel(root: Path, p: str | Path) -> str:
    """``p`` relative to the study root; a file under the study's build directory outside
    it (``[build] dir``, ``ASP_BUILD_DIR``, or a ``build`` link to another disk) as
    ``build/<path below it>``, the name every reader of a record uses for it."""
    path = Path(p).resolve()
    try:
        return str(path.relative_to(root.resolve()))
    except ValueError:
        pass
    from agentsparse.study import build_root

    try:
        return str(Path("build") / path.relative_to(build_root(root).resolve()))
    except (ValueError, OSError):
        return str(p)
