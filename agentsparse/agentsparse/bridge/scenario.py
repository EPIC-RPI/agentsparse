"""Records of scenarios (contract results.md, "Scenario runs"): an ordered sequence of
calls of one or several units of one kernel over shared resident images (a KV writer's
appends and an attention engine's frames over the image it writes), each call judged, the
images judged against golden images along the way and at the end. One run of a scenario is
**one record**, through the package's record writer.

A scenario runs **host-driven** (:class:`Log` over a ``runtime.open_kernel`` session: the
host makes each call) or **as one sequencer program** (:func:`from_program`: the same calls
recorded into a ``runtime.program.Program``, its ``run_fastsim``/``run_card`` result). Both
leave the same **run document** and the same record shape, and both name the scenario by
``scenario_sha256``: the digest of its initial images and of its calls in order, each by
``runtime.session.call_identity`` (unit, frames, frame bytes, cfg_user, stream sha256), so a
host-driven run and a program run of the same calls carry the same digest and compare
call by call. A program run's record also names its program (``program_sha256``,
``seq.digest``), as its program-run record does (``bridge.program_run``).

Run document (JSON)::

    {"format": "scenario-run", "version": "1.0", "backend": "fastsim", "mode": "host",
     "name": "decode16", "kernel": {"units": [...], "studies": {root: {commit, dirty}}},
     "clk_mhz": 300, "initial": {label: sha256}, "scenario_sha256": "...",
     "calls": [{"step", "unit", "identity", "bit_exact", "images": {label: bool},
                "cycles", "cycle_source"}],
     "end": {label: {"bytes", "bit_exact", "sha256"}},
     "control": {"name", "caught", "first_failing_call"}   # a negative control, optional
     "program": {"sha256", "records"}                        # mode seq only
    }

Record (:func:`build`): ``link: function``, tier ``sim_rtl`` (``fastsim``, ``sim``; with
``params.memory``) or ``fpga`` (card), ``unit`` the called units joined by ``+``, workload
the scenario's name. Metrics: ``calls``, ``calls_judged``, ``calls_equal``,
``image_checks``, ``images_equal``, ``end_bit_exact``, ``end_bytes_checked``, per unit
``cycles_<unit>_{min,median,mean,max}`` and ``cycles_<unit>_total``, ``steps`` and
``cycles_per_step_mean`` (when calls carry ``step``), ``judgments`` (outputs, image checks
and end images judged), ``bit_exact`` (every judgment held; ABSENT when nothing was
judged: zero judgments are no verdict, not an exact run), and for a negative control
``control_caught``. ``ok``: at least one judgment was made and every one held (a control
run: the control was caught, i.e. a judgment failed where it had to); a run that judged
nothing is ``ok: false`` with the note saying so (amended 2026-11-25).
**On the card** (amended 2026-11-25) the record names what ran with the identity every
card run carries (``results.card_identity``: the document's ``identity``, read by
:meth:`Log.document` while the sessions still hold the card, with the UUID the card held;
else read when recorded from the document's ``xclbin`` and ``started``,
``identity_read = record``); a card scenario whose document names no bitstream is
IDENTITY UNVERIFIED, and one whose identity names a simulator backend is refused.
``tools``:
``scenario_run = "1"`` (the marker), ``scenario_sha256``, ``mode`` (``host``/``seq``),
``kernel_units``, ``cycle_source``, per study of the kernel ``study_commit:<name>`` (commit
and ``+dirty``), ``program_sha256`` in ``seq`` mode, ``control`` for a control run. The
dossier lists them in a table of their own ("Scenario runs") and in no other table,
answer or check; records written before have no ``scenario_run`` and read as before.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BridgeError

MARK = "scenario_run"  #: ``tools`` key on every record this module makes
BACKEND_TIER = {"card": "fpga", "fastsim": "sim_rtl", "sim": "sim_rtl", "golden": "model"}
HOST_CYCLES = "busy_cycles (the shell's counter, the call simulated from reset)"
SEQ_CYCLES = "unit start to done (the program's timeline, one simulation)"


def is_scenario_run(rec: dict[str, Any]) -> bool:
    """A record of a scenario run (this module's marker)."""
    return str((rec.get("tools") or {}).get(MARK, "")) == "1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def _bytes(a: Any) -> bytes:
    if isinstance(a, bytes | bytearray | memoryview):
        return bytes(a)
    return np.ascontiguousarray(np.asarray(a)).tobytes()


def scenario_digest(initial: dict[str, str], identities: list[dict[str, Any]]) -> str:
    """The scenario's identity (module doc): initial images and the calls in order."""
    blob = json.dumps({"initial": dict(sorted(initial.items())), "calls": identities},
                      sort_keys=True).encode()
    return _sha(blob)


def kernel_studies(units: list[Any]) -> dict[str, dict[str, Any]]:
    """``{study root: {"commit", "dirty", "name"}}`` of the study units of a kernel (the
    git checkout each unit's study is in; ``dirty``: a modified source, as a record's
    ``source.dirty`` counts it: prose, records and generated reports do not count)."""
    from agentsparse.hwtools import launch
    from agentsparse.results.records import _dirty_pathspec, only_sources

    out: dict[str, dict[str, Any]] = {}
    for u in units:
        root = getattr(u, "root", None)
        if root is None or str(root) in out:
            continue
        head = launch.git(["-C", str(root), "rev-parse", "HEAD"], timeout=30)
        st = launch.git(["-C", str(root), "status", "--porcelain", "--no-renames",
                         *_dirty_pathspec()],
                        timeout=60)
        changed = only_sources(root, [ln[3:] for ln in str(st.stdout).splitlines()
                                      if ln.strip()]) if st.ok else []
        g = ({"commit": head.stdout.strip(), "dirty": bool(changed)}
             if head.ok else {"commit": "", "dirty": None})
        name = Path(root).name
        try:
            from agentsparse import study as _study

            name = _study.load(Path(root)).name or name
        except Exception:  # noqa: BLE001 - the directory's name is a fine label
            pass
        out[str(root)] = {**g, "name": name}
    return out


class Log:
    """A host-driven scenario over a ``runtime.Kernel`` (module doc): :meth:`initial` names
    each shared image before the first call, :meth:`call` makes and judges one call,
    :meth:`check` judges an image now, :meth:`end` judges an image at the end;
    :meth:`document` is the run document."""

    def __init__(self, kernel: Any, name: str) -> None:
        from datetime import datetime

        self.kernel, self.name = kernel, name
        self.started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.initial_sha: dict[str, str] = {}
        self.rows: list[dict[str, Any]] = []
        self.ends: dict[str, dict[str, Any]] = {}

    def initial(self, label: str, tensor: Any) -> None:
        self.initial_sha[label] = _sha(_bytes(tensor.cpu()))

    def call(self, unit: str, *operands: Any, want: Any = None, step: int | None = None,
             images: dict[str, tuple[Any, Any]] | None = None, **kw: Any) -> Any:
        """``kernel.call(unit, *operands, **kw)``, judged: its output against ``want`` (the
        reference's output bytes or array; None: not judged), then each ``images[label] =
        (tensor, want bytes)`` (the image the call left, against the reference image; a
        longer tensor's bytes past ``want`` must be zero)."""
        from agentsparse.runtime.session import RuntimeCallError, call_identity

        sess = self.kernel.session(unit)
        row: dict[str, Any] = {"unit": sess.unit.name}
        if step is not None:
            row["step"] = int(step)
        try:
            y = sess.call(*operands, **kw)
        except RuntimeCallError as exc:  # a simulated call judged by the runtime itself
            row.update(error=str(exc)[:400], bit_exact=False)
            self.rows.append(row)
            return None
        row["identity"] = call_identity(sess.last_plan)
        c = sess.counters() if sess.backend.name != "golden" else {}
        busy = (c.get("counters") or {}).get("busy_cycles")
        if busy is not None:
            row["cycles"] = int(busy)
        if want is not None:
            row["bit_exact"] = _bytes(y) == _bytes(want)
        if images:
            row["images"] = {lb: image_equal(t, w) for lb, (t, w) in images.items()}
        self.rows.append(row)
        return y

    def check(self, label: str, tensor: Any, want: Any) -> bool:
        """Judge an image now (between calls), as the last call's ``images``."""
        eq = image_equal(tensor, want)
        if self.rows:
            self.rows[-1].setdefault("images", {})[label] = eq
        return eq

    def end(self, label: str, tensor: Any, want: Any) -> bool:
        got = _bytes(tensor.cpu())
        w = _bytes(want)
        eq = image_equal(tensor, want)
        self.ends[label] = {"bytes": len(got), "bit_exact": eq, "sha256": _sha(got),
                            "want_sha256": _sha(w)}
        return eq

    def document(self, **extra: Any) -> dict[str, Any]:
        k = self.kernel
        units = [s.unit for s in k.sessions.values()]
        backend = k.backend
        clk = None
        for s in k.sessions.values():
            clk = clk or (s.counters().get("clk_mhz") if backend != "golden" else None)
        doc = document_of(self.name, backend, "host", units, list(k.units), self.initial_sha,
                          self.rows, self.ends, clk_mhz=clk or k.first.p.get("CLK_MHZ"),
                          cycle_source=HOST_CYCLES)
        if backend == "card":
            doc.update(card_run(k, self.started))
        doc.update(extra)
        return doc


def card_run(kernel: Any, started: str) -> dict[str, Any]:
    """What a host-driven card scenario names of the card while its sessions still hold
    it: the bitstream (``xclbin``), when the run started, and its identity read now
    (``results.card_identity.card_identity`` with the card check of the UUID the card
    holds, ``loaded_on_card``), as the record's ``tools`` take it."""
    from agentsparse.results.card_identity import card_identity, loaded_on_card

    card = next((getattr(s.backend, "card", None) for s in kernel.sessions.values()
                 if getattr(getattr(s.backend, "card", None), "xclbin", None)), None)
    if card is None:
        return {"started": started}
    loaded = loaded_on_card(getattr(card, "card", 0))
    return {"xclbin": str(card.xclbin), "started": started,
            "identity": card_identity(card.xclbin, compat=getattr(card, "compat", None),
                                      started=started, loaded=loaded)}


def image_equal(tensor: Any, want: Any) -> bool:
    """The tensor's bytes start with ``want`` and are zero after it (an image laid out for
    more tokens than written so far)."""
    got = _bytes(tensor.cpu() if hasattr(tensor, "cpu") else tensor)
    w = _bytes(want)
    return got[:len(w)] == w and not any(got[len(w):])


def document_of(name: str, backend: str, mode: str, units: list[Any], kernel_units: list[str],
                initial: dict[str, str], rows: list[dict[str, Any]],
                ends: dict[str, dict[str, Any]], *, clk_mhz: Any = None,
                cycle_source: str = "", memory: str | None = None) -> dict[str, Any]:
    ids = [r.get("identity") for r in rows]
    doc: dict[str, Any] = {
        "format": "scenario-run", "version": "1.0", "backend": backend, "mode": mode,
        "name": name, "kernel": {"units": list(kernel_units),
                                 "studies": kernel_studies(units)},
        "clk_mhz": clk_mhz, "initial": dict(initial), "calls": rows, "end": dict(ends),
        "cycle_source": cycle_source,
        "scenario_sha256": scenario_digest(initial, [i for i in ids if i is not None])
        if all(i is not None for i in ids) else None}
    if memory is None and backend in ("fastsim", "sim"):
        from agentsparse.harness.memory_path.sim.memory import selected_preset

        memory = selected_preset()
    if memory:
        doc["memory"] = memory
    return doc


def from_program(prog: Any, run: dict[str, Any], *, name: str, backend: str,
                 kernel_units: list[str], initial: dict[str, str],
                 wants: list[Any], images: dict[str, tuple[int, Any]] | None = None,
                 steps: list[int | None] | None = None) -> dict[str, Any]:
    """The run document of the scenario run as one sequencer program (module doc):
    ``prog`` the compiled ``Program`` whose recorded calls are the scenario's, ``run`` its
    ``run_fastsim(mode="seq", extra_regions=[...])`` result (``regions``: each call's output
    as it stood when the call was over; ``final_regions`` after the calls' own: the images
    at the end; on the card the same keys from the calls' output tensors and the images
    read after ``run_card``, with its ``status`` and the trace's cycles as ``timeline``),
    ``wants`` each call's reference output, ``images`` ``{label: (index among the extra
    regions, want bytes)}`` judged at the end."""
    from agentsparse.harness.operator.model import seq as S
    from agentsparse.runtime.session import call_identity

    calls = prog.calls
    if len(wants) != len(calls):
        raise BridgeError(f"{len(wants)} reference outputs for {len(calls)} calls")
    tl = (run.get("timeline") or {}).get("calls") or []
    regions = run.get("regions") or []
    rows = []
    for k, rc in enumerate(calls):
        row: dict[str, Any] = {"unit": rc.plan.unit.name,
                               "identity": call_identity(rc.plan)}
        if steps is not None and steps[k] is not None:
            row["step"] = int(steps[k])
        if k < len(tl):
            row["cycles"] = int(tl[k]["unit_cycles"])
        if wants[k] is not None and k < len(regions):
            w = _bytes(wants[k])
            row["bit_exact"] = regions[k][:len(w)] == w
        rows.append(row)
    ends: dict[str, dict[str, Any]] = {}
    for label, (idx, want) in (images or {}).items():
        got = (run.get("final_regions") or [])[len(calls) + idx]
        w = _bytes(want)
        ends[label] = {"bytes": len(got), "bit_exact": got[:len(w)] == w and not any(got[len(w):]),
                       "sha256": _sha(got), "want_sha256": _sha(w)}
    units = list({id(rc.plan.unit): rc.plan.unit for rc in calls}.values())
    doc = document_of(name, backend, "seq", units, kernel_units, initial, rows, ends,
                      clk_mhz=run.get("clk_mhz"), cycle_source=SEQ_CYCLES,
                      memory=run.get("memory"))
    c = prog.compiled
    # the sequencer's STATUS: decoded by run_card, raw in a fastsim program run's reads
    halt = run.get("status") if isinstance(run.get("status"), dict) else (
        S.status_fields(int((run.get("reads") or {}).get("seq_status", 0)))
        if run.get("reads") else None)
    for key in ("xclbin", "started", "identity"):  # a card run's (runtime.program.run_card)
        if run.get(key):
            doc[key] = run[key]
    doc["program"] = {"sha256": prog.digest(), "records": len(c.records), "halt": halt}
    halt = doc["program"]["halt"] or {}
    # the program ran and halted normally (HALT, no error code)
    doc["ok_run"] = bool(run.get("ok")) and bool(halt.get("done")) and not halt.get("code")
    return doc


def _stats(values: list[int], name: str) -> dict[str, Any]:
    if not values:
        return {}
    return {f"{name}_min": (min(values), "cycles"),
            f"{name}_median": (int(statistics.median_low(values)), "cycles"),
            f"{name}_mean": (round(statistics.fmean(values), 2), "cycles"),
            f"{name}_max": (max(values), "cycles"), f"{name}_total": (sum(values), "cycles")}


def build(root: Path | None, doc: dict[str, Any], *, path: Path | None = None,
          control: str | None = None) -> dict[str, Any]:
    """The record of one scenario run (module docstring), validated, not yet written.
    ``control``: the name of a negative control this run is (then ``ok`` means the checks
    caught it: some judgment failed)."""
    from agentsparse.results import records as rec_mod

    backend = str(doc.get("backend") or "")
    if backend not in BACKEND_TIER:
        raise BridgeError(f"backend {backend!r}: one of {sorted(BACKEND_TIER)}")
    tier = BACKEND_TIER[backend]
    rows = list(doc.get("calls") or [])
    if not rows:
        raise BridgeError("a scenario run with no calls")
    judged = [r for r in rows if r.get("bit_exact") is not None]
    img = [v for r in rows for v in (r.get("images") or {}).values()]
    ends = doc.get("end") or {}
    m: dict[str, Any] = {"calls": (len(rows), "count"),
                         "calls_judged": (len(judged), "count"),
                         "calls_equal": (sum(1 for r in judged if r["bit_exact"]), "count"),
                         "image_checks": (len(img), "count"),
                         "images_equal": (sum(1 for v in img if v), "count")}
    if ends:
        m["end_bit_exact"] = all(e["bit_exact"] for e in ends.values())
        m["end_bytes_checked"] = (sum(int(e["bytes"]) for e in ends.values()), "bytes")
    units = []
    for r in rows:
        if r["unit"] not in units:
            units.append(r["unit"])
    for u in units:
        m.update(_stats([int(r["cycles"]) for r in rows if r["unit"] == u
                         and r.get("cycles") is not None], f"cycles_{u}"))
    steps: dict[int, int] = {}
    for r in rows:
        if r.get("step") is not None and r.get("cycles") is not None:
            steps[int(r["step"])] = steps.get(int(r["step"]), 0) + int(r["cycles"])
    if steps:
        m["steps"] = (len(steps), "count")
        m["cycles_per_step_mean"] = (round(statistics.fmean(steps.values()), 2), "cycles")
    judgments = [bool(r["bit_exact"]) for r in judged] + [bool(v) for v in img] + [
        bool(e["bit_exact"]) for e in ends.values()]
    checks = judgments + [not r.get("error") for r in rows]
    held = all(checks)
    m["judgments"] = (len(judgments), "count")
    if judgments:  # nothing judged: no verdict, never "exact"; errors are counted apart
        m["bit_exact"] = all(judgments)
    first_bad = next((k for k, r in enumerate(rows) if r.get("error") or r.get("bit_exact")
                      is False or not all((r.get("images") or {}).values())), None)
    if control:
        # the one rule of every record kind (results.controls.check_failure): a judgment
        # that failed catches; a run that judged nothing (a call that only errored) does not
        from agentsparse.results import controls

        probe = {"link": "function", "tier": tier, "ok": bool(judgments) and held,
                 "metrics": {k: {"value": v[0] if isinstance(v, tuple) else v}
                             for k, v in m.items()}}
        caught = controls.check_failure(probe)
        m["control_caught"] = caught
        ok = caught
    else:
        ok = bool(judgments) and held and bool(doc.get("ok_run", True))
    k = doc.get("kernel") or {}
    tools: dict[str, str] = {MARK: "1", "backend": backend, "mode": str(doc.get("mode")),
                             "scenario_sha256": str(doc.get("scenario_sha256") or ""),
                             "kernel_units": ",".join(k.get("units") or []),
                             "cycle_source": str(doc.get("cycle_source") or "")}
    for _, s in sorted((k.get("studies") or {}).items()):
        tools[f"study_commit:{s.get('name')}"] = str(s.get("commit") or "")[:12] + (
            "+dirty" if s.get("dirty") else "")
    if doc.get("program"):
        tools["program_sha256"] = str(doc["program"].get("sha256") or "")
    if control:
        tools["control"] = control
    params: dict[str, Any] = {}
    note_id = ""
    if backend == "card":
        from agentsparse.results.card_identity import card_identity, simulator_refusal

        ident = doc.get("identity")
        if isinstance(ident, dict) and ident:
            tools.update({str(a): str(b) for a, b in ident.items()})
            tools["identity_read"] = "run"
        else:  # read now, from the file the document names (it may have changed since)
            tools.update(card_identity(doc.get("xclbin"), started=doc.get("started")))
            tools["identity_read"] = "record"
        why = simulator_refusal(tier, tools)
        if why:
            raise BridgeError(f"scenario {doc.get('name')!r}: {why}")
        tools["backend"] = backend
        if tools.get("identity_unverified"):
            note_id = f"IDENTITY UNVERIFIED ({tools['identity_unverified']}); "
    if doc.get("clk_mhz"):
        params["clk_mhz"] = float(doc["clk_mhz"])
    if doc.get("memory") and tier == "sim_rtl":
        params["memory"] = str(doc["memory"])
        tools["memory"] = str(doc["memory"])
    unit = "+".join(units)
    first = (f"; first failing call {first_bad} ({rows[first_bad]['unit']}, step "
             f"{rows[first_bad].get('step')})" if first_bad is not None else "")
    nothing = "" if judgments else (
        "NO JUDGMENT MADE (no call output, image or end image compared): no verdict, "
        "recorded as not ok; ")
    note = (f"{note_id}{nothing}a scenario run ({doc.get('mode')}-driven, {backend}): "
            f"{doc.get('name')}, "
            f"{len(rows)} calls of {unit}, scenario {str(doc.get('scenario_sha256'))[:12]}; "
            f"{m['calls_equal'][0]} of {len(judged)} outputs and {m['images_equal'][0]} of "
            f"{len(img)} image checks equal the references"
            + (f", end images {'equal' if m.get('end_bit_exact') else 'NOT equal'}" if ends
               else "") + first
            + (f"; NEGATIVE CONTROL {control}: "
               f"{'caught' if m['control_caught'] else 'NOT caught'}" if control else ""))
    artifacts = []
    if path is not None:
        try:
            artifacts = [path.resolve().relative_to(Path(root).resolve()).as_posix()
                         if root is not None else str(path)]
        except ValueError:
            artifacts = [str(path)]
    kw: dict[str, Any] = {"unit": unit}
    if root is None:
        kw |= {"study": "scenario", "visibility": "private", "harness": "operator"}
    return rec_mod.record(root, link="function", tier=tier, metrics=m, tools=tools,
                          params=params, role="candidate", estimated=tier == "model", ok=ok,
                          workload=str(doc.get("name") or "scenario"), artifacts=artifacts,
                          note=note, **kw)


def write(target: Path, doc: dict[str, Any], **kw: Any) -> tuple[dict[str, Any], Path]:
    """Build the record (:func:`build`, in the study at ``target``) and append it."""
    from agentsparse import study as _study
    from agentsparse.results import records as rec_mod

    try:
        root: Path | None = _study.find_root(Path(target))
    except _study.StudyError:
        root = None
    rec = build(root, doc, **kw)
    return rec, rec_mod.append(target, rec)


__all__ = ["BACKEND_TIER", "Log", "MARK", "build", "document_of", "from_program",
           "image_equal", "is_scenario_run", "kernel_studies", "scenario_digest", "write"]
