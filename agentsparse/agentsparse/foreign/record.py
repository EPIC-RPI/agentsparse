"""The record of a foreign-xclbin run, through the package's record writer.

One record per run: ``tier: fpga``, ``harness: foreign``; ``link: function`` when the job
checks its outputs (``[expect]``: ``bit_exact``; ``outputs_checked``, the outputs compared;
``outputs_equal``, those equal to their reference; ``outputs_changed``, those equal and
not the same as what was filled into their own range, the only ones that show the kernel
wrote anything), else ``behaviour``. A run whose every output is equal and none changed
is ``behaviour`` too, with a note: each comparison would have passed had the kernel never
run. ``ok`` is false when the kernel did not complete or an output differs.

What ran (``tools``, all strings): the identity every card-run record carries,
:func:`agentsparse.results.card_identity.card_identity` (shared with the engine-run
records of ``bridge.engine_run``, same keys): ``backend = card``, ``bitstream`` (path),
``xclbin_sha256``, ``xclbin_uuid``, ``xclbin_interface_uuids``, ``xclbin_platform``,
``interface_uuid`` (the one the card check matched), ``card_shell``, ``device`` (BDF),
``xrt``, ``clk_mhz`` / ``requested_mhz`` (the kernel clock the xclbin carries),
``bitstream_build`` / ``bitstream_linked`` when the xclbin has a build directory beside it,
``card_xclbin_uuid`` / ``card_xclbin_check`` (what the card held after the run, read under
the lock: another UUID than ``xclbin_uuid`` makes the identity unverified),
``identity_verified`` (and ``identity_unverified``, why not); then this runner's own:
``kernel``, ``job`` (path), ``job_sha256``, ``inputs_sha256`` (every filled byte range and
the scalars, digested under the card lock when the helper was started and checked again
once it had read them), ``runner`` (the helper and its digest), ``card_lock`` (which card
lock the run held, or that it took none: :class:`.runner.CardLock`), and
``foreign_run = "1"``, the
marker of the record's maker, as ``engine_run`` is there. A job that leaves arguments
unset names them (``unset_args``); buffers placed on a bank are listed with their bank
(``placed_buffers``, ``absolute`` when the run checked the address against the bank's
base); a raw-register run says ``mode = raw``.

Metrics: the helper's phase times in microseconds (``xclbin_load_us``, ``alloc_us``,
``fill_us``, ``h2d_us``, ``kernel_us``: start to done of the one ``xrt::run``, ``d2h_us``,
``write_us``, ``total_us``) and the bytes moved (``bytes_to_device``,
``bytes_from_device``). ``kernel_us`` is one call's host-timed span, not a throughput
claim (AGENTS.md rule 7); in raw mode it spans the start write to the poll that saw the
done bits, and ``done_polls`` counts the polls. A done word whose done bits were already set
before the start (an earlier run left them) is said in ``done_before_start`` (hex) and
``stale_done_cleared_by`` (``read`` or ``after``) and in the note; a run refused for it has
no register metric. Registers a raw run reads afterwards are metrics, of a run that ran
only: ``metric`` / ``unit`` as the job names them, else ``reg_<name>`` in ``word``; a
metric name the runner records itself is refused at load (:data:`.job.RESERVED_METRICS`).
``params``: the scalar arguments and ``clk_mhz``.

Where it goes: ``[record] to`` (a records file, or a study directory), else the study the
job file is in (or, failing that, the working directory: :func:`.job.study_of`), else
``<outdir>/records.jsonl``. In a study the record takes the study's ``study`` and
``visibility`` (a ``[record] study`` or ``visibility`` that contradicts them is refused
before the card is touched, :func:`check`); ``unit`` is the kernel (or ``[record] unit``),
never the study's top: a foreign kernel is not the study's design, and the dossier shows
these records in a table of their own. Outside a study ``study`` defaults to ``foreign``
and ``visibility`` to ``private`` (a foreign design is not ours to publish).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse import study as _study
from agentsparse.results import records as rec_mod

from . import job as jobmod

MARK = "foreign_run"
PHASES = (("load_s", "xclbin_load_us"), ("alloc_s", "alloc_us"), ("fill_s", "fill_us"),
          ("h2d_s", "h2d_us"), ("kernel_s", "kernel_us"), ("d2h_s", "d2h_us"),
          ("write_s", "write_us"), ("total_s", "total_us"))


def _target(job: jobmod.Job) -> tuple[Path, Path | None]:
    """(records file or study directory to append to, study directory or None)."""
    to = job.record.get("to")
    if to is None:
        if job.study is not None:
            return job.study, job.study
        return job.outdir / "records.jsonl", None
    to = Path(to)
    if to.suffix == ".jsonl":
        try:
            return to, _study.find_root(to.parent)
        except _study.StudyError:
            return to, None
    return to, to


def check(job: jobmod.Job) -> None:
    """Refuse, before the card, a ``[record]`` that contradicts the study it goes into
    (its ``study`` or ``visibility``). Raises :class:`.job.JobError`."""
    _, study_dir = _target(job)
    if study_dir is None:
        return
    try:
        st = _study.load(study_dir)
    except _study.StudyError as exc:
        raise jobmod.JobError([f"record: {exc}"], str(job.path)) from None
    spec, problems = job.record, []
    if spec.get("study") and spec["study"] != st.name:
        problems.append(f"record: study {spec['study']!r} is not the study it records into "
                        f"({st.name!r} at {st.root}); name another target with `to`")
    if spec.get("visibility") and spec["visibility"] != st.visibility:
        problems.append(f"record: visibility {spec['visibility']!r} contradicts study "
                        f"{st.name!r} ({st.visibility})")
    if problems:
        raise jobmod.JobError(problems, str(job.path))


def _artifact(path: Path, study_dir: Path | None) -> str:
    """A path relative to the study root when it is inside the study (results.md)."""
    if study_dir is not None:
        try:
            return path.resolve().relative_to(Path(study_dir).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def build(out: Any, plan: jobmod.Plan) -> dict[str, Any]:
    """The record of ``out`` (a :class:`.runner.Outcome`), validated, not yet written."""
    from agentsparse.results.card_identity import card_identity

    job, inf, res = out.job, out.info, out.result
    spec = job.record
    tools: dict[str, str] = {
        MARK: "1",
        **card_identity(inf.get("path") or job.xclbin, info=inf, compat=out.compat,
                        sha256=inf.get("sha256"), started=out.started,
                        loaded=getattr(out, "loaded", None) or None),
        "kernel": plan.kernel, "job": str(job.path), "job_sha256": job.sha256,
        "inputs_sha256": out.inputs_sha256, "runner": out.helper,
    }
    if getattr(out, "card_lock", ""):
        tools["card_lock"] = out.card_lock
    if res.get("idle_before_start"):
        tools["idle_before_start"] = str(res["idle_before_start"])
    metrics: dict[str, Any] = {}
    for src, name in PHASES:
        if isinstance(res.get(src), int | float):
            metrics[name] = (round(float(res[src]) * 1e6, 1), "us")
    for name in ("bytes_to_device", "bytes_from_device"):
        if isinstance(res.get(name), int):
            metrics[name] = (res[name], "bytes")
    stale = ""
    if plan.raw is not None:
        tools["mode"] = "raw"
        regs = (res.get("registers") or {}) if out.ran else {}
        for r in plan.raw.reads:
            if isinstance(regs.get(r.name), int):
                metrics[r.metric or f"reg_{r.name}"] = (regs[r.name], r.unit)
        if out.ran and isinstance(res.get("polls"), int):
            metrics["done_polls"] = (res["polls"], "count")
        before = res.get("done_before_start")
        if isinstance(before, int) and before & plan.raw.done[1]:
            tools["done_before_start"] = f"0x{before:x}"
            if res.get("stale_done_cleared_by"):
                tools["stale_done_cleared_by"] = str(res["stale_done_cleared_by"])
                stale = (f"the done bit(s) were set before the start (0x{before:x}, left by "
                         f"an earlier run) and cleared by the {res['stale_done_cleared_by']} "
                         "before this run started")
    if plan.unset:
        tools["unset_args"] = ",".join(plan.unset)
    placed = [b for b in plan.buffers if b.placed]
    if placed:
        tools["placed_buffers"] = ",".join(
            (b.memory if b.name == b.memory else f"{b.name}@{b.memory}")
            + (" absolute" if b.must_be_at is not None else "") for b in placed)
    link = spec.get("link")
    unshown = ""
    if out.checks:
        from .runner import outputs_changed

        equal = sum(1 for c in out.checks.values() if c.get("equal"))
        changed = outputs_changed(out.checks)
        metrics.update(bit_exact=equal == len(out.checks),
                       outputs_checked=(len(out.checks), "count"),
                       outputs_equal=(equal, "count"),
                       outputs_changed=(changed, "count"))
        link = link or "function"
        if equal == len(out.checks) and changed == 0:
            # every comparison would have passed had the kernel never run
            link = "behaviour"
            unshown = (f"behaviour, not function: each of the {equal} equal output(s) is "
                       "byte for byte what its buffer held before the run (its fills, "
                       "zeros elsewhere), so the comparisons do not show that the kernel "
                       "wrote anything")
    params: dict[str, Any] = {n: v for n, _i, _r, v in plan.scalars
                              if isinstance(v, int | float | str | bool)}
    if tools.get("clk_mhz"):
        params["clk_mhz"] = float(tools["clk_mhz"])
    _, study_dir = _target(job)
    note = spec.get("note") or ""
    if not out.ran:
        note = (note + " " if note else "") + f"run failed: {res.get('error')}"
    elif stale:
        note = (note + "; " if note else "") + stale
    if unshown:
        note = (note + "; " if note else "") + unshown
    kw: dict[str, Any] = {"unit": spec.get("unit", plan.kernel), "harness": "foreign"}
    if study_dir is None:
        kw |= {"study": spec.get("study", "foreign"),
               "visibility": spec.get("visibility", "private")}
    if tools.get("identity_unverified"):
        note = (f"IDENTITY UNVERIFIED ({tools['identity_unverified']})"
                + (f"; {note}" if note else ""))
    return rec_mod.record(
        study_dir, link=link or "behaviour", tier="fpga", metrics=metrics, tools=tools,
        params=params, variant=spec.get("variant"), role=spec.get("role", "candidate"),
        estimated=False, ok=out.ok, workload=spec.get("workload", job.name),
        artifacts=[_artifact(job.outdir / "run.json", study_dir)], note=note or None, **kw)


def write(out: Any, plan: jobmod.Plan) -> tuple[dict[str, Any], Path]:
    """Build the record and append it (``results.append``: validated, locked)."""
    rec = build(out, plan)
    target, _ = _target(out.job)
    return rec, rec_mod.append(target, rec)
