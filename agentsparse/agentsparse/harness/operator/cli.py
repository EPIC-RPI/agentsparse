"""``asp harness init|sim`` and ``asp deploy build|run`` for a study whose ``[harness] name``
is ``operator`` (``harness/cli.py`` hands over to these).

**Kernel level** (``asp harness sim``, the default; ``asp deploy run`` on the card). A
points file is a JSON list of calls::

    [{"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 8, "seed": 1,
      "omit": ["b"], "with_baseline": true, "baseline_params": {"N_IN": 256}}]

The operands of a call come from the unit's ``workload(point, params)`` hook when its
descriptor has one (``units.OperatorCall``), else every operand of the signature is drawn
at random (seeded: int8 over its range, wider types over +-2**20) except those in
``omit`` (optional operands only); ``frames`` (default 4) sizes the random operands, and
a record's ``params.frames`` is the frames the call had (its stream's rows: a workload
hook's own count; records before 2026-11-24 carried the point's 4 there). Each call runs
on the backend (``sim``: the whole
operator shell in simulation, tier ``sim_rtl``; ``card``: tier ``fpga``) through the
runtime and is compared with the golden model.

**Unit level** (``asp harness sim --level unit``). Each of the study's units (``[study]
units``, else its top; ``--unit`` selects) runs its own top testbench,
``tb/<unit>/test_<unit>.py``, at the study point (``--set``), in the harness's
:class:`~agentsparse.harness.operator.tb.common.OperatorUnitEnv` against the card memory
model (``OperandMemory``); what the testbench passes to ``report_traffic`` is recorded as
behaviour at ``sim_rtl`` with the memory preset in ``params.memory``. A testbench that
reports no traffic, or reports it from a ``FixedMemory`` (not a card model), records
nothing on the behaviour link.

**Baselines** (both levels; ``with_baseline``, on by default at unit level), in order:
a point's ``baseline_params`` (kernel level); ``study.toml [baseline] params`` (the same
unit at a dense point: ``{SELECT = 0, B = "@N_BLK_MAX"}``, ``@NAME`` taking the
candidate's value); ``[harness] baseline`` naming another unit (a dense reference unit of
the study or the package, run on the same operands); ``op_passthrough``, the slot's unit
0, only for a unit with no resident operand: it reads nothing, so it is no traffic
baseline, and a unit with resident operands is refused one. A baseline is recorded with
the candidate's params (role ``baseline``, the ``[baseline] variant``), so
``asp results vs-baseline`` and ``asp project`` pair them.

**Behaviour metrics** (both levels; ``harness.md``, operator): ``bit_exact``, ``elems``,
``cycles`` (busy cycles), ``cycles_per_elem``, ``bytes_read`` (resident beats x beat
bytes), ``useful_bytes``, ``requests``, ``beats_per_request``, ``port_efficiency``
(resident beats per busy cycle, a fraction), ``res_active_cycles`` (cycles with the
resident port in use), ``active_port_efficiency`` (beats per active cycle),
``preamble_cycles`` (busy cycles outside the active window); at kernel level also
``frames``, ``gbps``, ``occ_mean``, ``occ_max`` and the stream counts (``in_bytes``,
``out_bytes``, ``in_beats``, ``out_beats``, ``in_stall_cycles``, ``out_stall_cycles``);
on the card ``time_us`` and the ``wall_*`` split.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse import results
from agentsparse import study as _study
from agentsparse.study import build_root

from . import kernel, units

HARNESS = "operator"
FIXED_MEMORY = "fixed"  # tb.common.FixedMemory's name: no card model, never a behaviour
TRAFFIC_ENV = "ASP_OP_TRAFFIC"  # where tb.common.report_traffic writes (--level unit)
EXAMPLE_POINTS = [{"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 8,
                   "with_baseline": True},
                  {"unit": "op_passthrough", "params": {"N": 256}, "frames": 16}]
PASSTHROUGH_REFUSAL = (
    "{unit} reads resident operands ({names}) and its baseline would be op_passthrough, "
    "which reads none (bytes_read 0): no traffic baseline. State the dense baseline in "
    "study.toml: [baseline] params = {{...}} (this unit at a dense point, e.g. "
    '{{SELECT = 0, B = "@N_BLK_MAX"}}) or [harness] baseline = "<dense unit>" (a reference '
    "unit run on the same operands); or set with_baseline = false for this point.")


class BaselineError(SystemExit):
    """The baseline a point asks for cannot stand for it (exit status 2)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = 2


def _operands(unit: units.OperatorUnit, params: dict[str, Any], frames: int, seed: int,
              omit: list[str]) -> list[np.ndarray | None]:
    rng = np.random.default_rng(seed)
    out: list[np.ndarray | None] = []
    for spec in unit.operands:
        if spec["name"] in omit:
            if not spec.get("optional"):
                raise SystemExit(f"operand {spec['name']} of {unit.name} is not optional")
            out.append(None)
            continue
        shape = tuple(frames if d == "frames" else int(params.get(d, d)) for d in spec["shape"])
        dt = np.dtype(params.get(spec["dtype"], spec["dtype"]))
        lim = 128 if dt.itemsize == 1 else 1 << 20
        out.append(rng.integers(-lim, lim, shape).astype(dt))
    return out


def _capture_call(unit: units.OperatorUnit, pt: dict[str, Any], params: dict[str, Any],
                  root: Path | None) -> units.OperatorCall:
    """A point's call from an operator-frame capture (``"capture": "<stem>"``, relative to
    the study; ``"call": k`` picks one of its calls, default 0): the capture's operands,
    its per-call parameters, its expected rows and frames. The capture must be of this
    unit and made at the unit's build parameters."""
    from agentsparse.bridge import opframes
    from agentsparse.bridge.errors import BridgeError

    stem = Path(str(pt["capture"]))
    if not stem.is_absolute() and root is not None:
        stem = root / stem
    try:
        cap = opframes.read(stem)
    except BridgeError as exc:
        raise SystemExit(f"capture {pt['capture']}: {exc}") from None
    if cap.unit != unit.name:
        raise SystemExit(f"capture {pt['capture']} is of unit {cap.unit}, the point's is "
                         f"{unit.name}")
    call = cap.call(int(pt.get("call", 0)))
    built = {k: v for k, v in call.params.items()
             if k in unit.build_keys and params.get(k) != v}
    if built:
        raise SystemExit(f"capture {pt['capture']} was made at {built}; the unit is built at "
                         f"{ {k: params.get(k) for k in built} }")
    cfg = {k: v for k, v in call.params.items() if k in unit.per_call}
    return units.OperatorCall(list(call.operands), cfg=cfg, useful_bytes=call.useful_bytes,
                              elems=len(call.expected), workload=cap.stem,
                              expected=call.expected, frames=call.frames)


def call_of(unit: units.OperatorUnit, pt: dict[str, Any], params: dict[str, Any],
            root: Path | None = None) -> units.OperatorCall:
    """The point's call: an operator-frame capture (``capture``), the unit's ``workload``
    hook, else seeded random operands."""
    frames = int(pt.get("frames", 4))
    if pt.get("capture"):
        call = _capture_call(unit, pt, params, root)
        pt["frames"] = len(call.expected)
    elif unit.workload is not None:
        call = units.OperatorCall.of(unit.workload(pt, params))
    else:
        call = units.OperatorCall(_operands(unit, params, frames, int(pt.get("seed", 0)),
                                            list(pt.get("omit", []))))
    stream = call.operands[0] if call.operands else None
    if call.elems is None:
        call.elems = int(stream.shape[0]) if stream is not None and stream.ndim else frames
    if call.useful_bytes is None:
        call.useful_bytes = int(sum(op.nbytes for op, spec in zip(call.operands, unit.operands,
                                                                   strict=False)
                                    if op is not None and spec["role"] == "resident"))
    return call


def frames_of(unit: units.OperatorUnit, operands: list[Any], default: int) -> int:
    """The frames a run's call had: its stream operand's rows (a ``workload`` hook's
    stimuli decide them, not the point's ``frames``, which only seeded random operands
    and captures follow); ``default`` when the stream has no shape."""
    for spec, op in zip(unit.operands, operands, strict=False):
        if spec["role"] == "stream" and op is not None and getattr(op, "ndim", 0):
            return int(op.shape[0])
    return default


def run_useful_bytes(call: units.OperatorCall, role: str, unit: units.OperatorUnit,
                     operands: list[Any]) -> int | None:
    """The ``useful_bytes`` of one run: the candidate's are the call's (a capture's
    traces, a workload's declared payload); a baseline's are every resident byte its
    own operands hold (a dense baseline's result depends on all of them, and it reads
    them: the candidate's sparse payload is not its payload)."""
    if role == "candidate":
        return call.useful_bytes
    return int(sum(op.nbytes for op, spec in zip(operands, unit.operands, strict=False)
                   if op is not None and spec["role"] == "resident"))


def per_frame(timeline: list[list[int]] | None, y: Any, ref: Any, expected: Any = None,
              frames: list[dict[str, Any]] | None = None, beat_bytes: int | None = None
              ) -> list[dict[str, Any]]:
    """Per-frame results of one simulated call from fastsim's timeline (``frames`` in its
    counters: per output frame its end cycle from the unit's start, the resident requests,
    requested and delivered beats so far, and its input's end cycle): ``cycles`` (from the
    previous frame's output to this one's; the first from the start), ``requests``,
    ``beats_delivered`` and ``bytes_read`` in that window, ``latency_cycles`` (its last
    input beat to its output), ``bit_exact`` (its row equals the golden model's, and the
    capture's expected row when there is one) and the capture's identity of the frame.
    Requests and beats are counted by time window: with two frames in flight a window
    holds parts of both. Empty without a timeline (the ``sim`` backend)."""
    if not timeline:
        return []
    bb = beat_bytes or units.slot_params()["BEAT_BYTES"]
    out, prev = [], [0, 0, 0, 0, 0]
    for k, row in enumerate(timeline):
        ok = bool(np.array_equal(y[k], ref[k]))
        if expected is not None:
            ok = ok and bool(np.array_equal(y[k], expected[k]))
        f = {"frame": k, "cycles": int(row[0] - prev[0]), "requests": int(row[1] - prev[1]),
             "beats_requested": int(row[2] - prev[2]), "beats_delivered": int(row[3] - prev[3]),
             "latency_cycles": int(row[0] - row[4]), "bit_exact": ok}
        f["bytes_read"] = f["beats_delivered"] * bb
        if frames is not None and k < len(frames):
            from agentsparse.bridge.opframes import IDENTITY

            f["identity"] = {i: frames[k][i] for i in IDENTITY if frames[k].get(i) is not None}
        out.append(f)
        prev = row
    return out


def readback_of(call: units.OperatorCall, unit: units.OperatorUnit) -> Any:
    """The resident ranges a run of ``unit`` reads back after the call: the call's
    ``readback`` (declared by the unit's workload hook) when the unit has a golden image
    to judge them against (``golden_resident``), else none. A call that declares ranges
    for a unit without one is refused (nothing could judge them)."""
    if not call.readback:
        return None
    rb = call.readback
    named = {(v[0] if isinstance(v, list | tuple) else v) for v in rb.values()} \
        if isinstance(rb, dict) else set(rb)
    if not named & {s["name"] for s in unit.operands}:
        return None  # another unit (a baseline on other operands): nothing of it to read
    if unit.golden_resident is None:
        raise SystemExit(f"{unit.name}: the call names resident ranges to read back "
                         f"({sorted(named)}) but its descriptor has no golden_resident to "
                         "judge them against")
    return call.readback


def judge_readback(got: dict[str, bytes], want: dict[str, bytes]) -> dict[str, Any]:
    """Per read-back range: its bytes, whether they equal the golden image's, the first
    differing byte."""
    out = {}
    for label, w in want.items():
        g = got.get(label, b"")
        diff = next((i for i, (a, b) in enumerate(zip(g, w, strict=False)) if a != b),
                    None if len(g) == len(w) else min(len(g), len(w)))
        out[label] = {"bytes": len(w), "bit_exact": g == w, "first_diff": diff}
    return out


def resident_operands(unit: units.OperatorUnit, operands: list[Any] | None = None
                      ) -> list[str]:
    """Names of the unit's resident operands (those given, when ``operands`` is)."""
    return [spec["name"] for k, spec in enumerate(unit.operands)
            if spec["role"] == "resident"
            and (operands is None or (k < len(operands) and operands[k] is not None))]


def _unit_for(name: str, root: Path | None) -> units.OperatorUnit:
    """The unit ``name`` inside the study at ``root``: the study's own unit wins over a
    framework or registered unit of the same name (``units.resolve``)."""
    return units.resolve(name, root)


def _resolve_at(baseline: dict[str, Any], values: dict[str, Any], where: str
                ) -> dict[str, Any]:
    """``[baseline] params`` with ``"@NAME"`` replaced by the candidate's ``NAME``."""
    out = {}
    for k, v in baseline.items():
        if isinstance(v, str) and v.startswith("@"):
            if v[1:] not in values:
                raise BaselineError(f"{where} {k} = {v!r}: no parameter {v[1:]!r}")
            v = values[v[1:]]
        out[k] = v
    return out


def baseline_plan(st: _study.Study | None, unit_name: str, values: dict[str, Any],
                  residents: list[str], point_params: dict[str, Any] | None = None
                  ) -> dict[str, Any] | None:
    """How the baseline of ``unit_name`` at ``values`` runs: ``{"mode": "params",
    "params": {...}}`` (the same unit at a dense point), ``{"mode": "unit", "unit":
    name}`` (a reference unit on the same operands), ``{"mode": "passthrough"}``, or
    ``None`` (``[harness] baseline = "none"``). ``residents``: the candidate's resident
    operands; with any, the pass-through is refused (:data:`PASSTHROUGH_REFUSAL`)."""
    variant = (st.baseline.get("variant") if st is not None else None) or None
    if point_params is not None:
        return {"mode": "params", "params": dict(point_params), "variant": variant}
    if st is not None and st.baseline_params:
        return {"mode": "params", "variant": variant,
                "params": _resolve_at(st.baseline_params, values, "[baseline] params")}
    name = str((st.harness.get("baseline") if st is not None else None) or kernel.BASELINE)
    if name == "none":
        return None
    if name != kernel.BASELINE:
        return {"mode": "unit", "unit": name, "variant": variant}
    if residents:
        raise BaselineError(PASSTHROUGH_REFUSAL.format(unit=unit_name,
                                                       names=", ".join(residents)))
    return {"mode": "passthrough", "variant": None}


def _jobs(st: _study.Study | None, unit: units.OperatorUnit, pt: dict[str, Any],
          params: dict[str, Any], ops: list[Any], root: Path | None
          ) -> list[tuple[str, units.OperatorUnit, dict[str, Any], list[Any], str | None]]:
    """The runs of one point: ``(role, unit, params, operands, variant)``, the candidate
    first, then its baseline when the point asks for one."""
    jobs: list[tuple[str, units.OperatorUnit, dict[str, Any], list[Any], str | None]] = [
        ("candidate", unit, params, ops, None)]
    if not pt.get("with_baseline"):
        return jobs
    plan = baseline_plan(st, unit.name, params, resident_operands(unit, ops),
                         pt.get("baseline_params"))
    if plan is None:
        pass
    elif plan["mode"] == "params":
        jobs.append(("baseline", unit, unit.params({**params, **plan["params"]}), ops,
                     plan["variant"]))
    elif plan["mode"] == "unit":
        base = _unit_for(plan["unit"], root)
        jobs.append(("baseline", base, base.params(
            {k: v for k, v in params.items() if k in base.param_defaults}), ops,
            plan["variant"]))
    else:
        base = units.get(kernel.BASELINE)
        x = ops[0]
        bp = base.params({"N": x.shape[1], "DTYPE": str(x.dtype)})
        jobs.append(("baseline", base, bp, [x], None))
    return jobs


def per_call_names(unit: units.OperatorUnit) -> set[str]:
    """The unit's run-time parameters (as ``runtime.Session.per_call_names``): a session
    built at the others serves every value of these."""
    if unit.per_call:
        return set(unit.per_call)
    if unit.build_keys:
        return set(unit.param_defaults) - set(unit.build_keys)
    return set()


class _Sessions:
    """One open session per unit and build (its parameters other than the run-time
    ones), shared by the candidate and the baseline of every point: a baseline that
    differs in a run-time parameter (``DENSE``) runs on the candidate's session, so the
    card opens once and fastsim builds once."""

    def __init__(self, backend: str, options: dict[str, Any]) -> None:
        self.options = dict(options)
        self.backend = backend
        # [harness.kernel] (composite.py): every point runs in the kernel holding these
        # units (runtime.open_kernel), its own unit's session of it
        self.kernel_refs: list[str] = list(self.options.pop("kernel_units", None) or [])
        self.engines: dict[str, Any] = {}  # unit -> its engine array (asp harness sim)
        self.open: dict[tuple[Any, ...], Any] = {}

    def key(self, unit: units.OperatorUnit, params: dict[str, Any]) -> tuple[Any, ...]:
        per = per_call_names(unit)
        return (unit.name, tuple(sorted((k, repr(v)) for k, v in params.items()
                                        if k not in per)))

    def get(self, unit: units.OperatorUnit, params: dict[str, Any]) -> Any:
        from agentsparse import runtime

        k = self.key(unit, params)
        if k not in self.open:
            opts = dict(self.options)
            names = [r.rpartition(units.STUDY_REF)[2] for r in self.kernel_refs]
            if self.kernel_refs and unit.name in names:
                if unit.name in self.engines:
                    raise BaselineError("--engines in a [harness.kernel] kernel: not built")
                refs = [unit if n == unit.name else r for r, n in zip(self.kernel_refs, names,
                                                                      strict=True)]
                kern = runtime.open_kernel(self.backend, refs, params={unit.name: params},
                                           **opts)
                self.open[k] = kern.session(unit.name)
                self.open[("kernel", *k)] = kern
                return self.open[k]
            if unit.name in self.engines:
                opts["engines"] = self.engines[unit.name]
            self.open[k] = runtime.open(self.backend, unit, params=params, **opts)
        return self.open[k]

    def close(self) -> None:
        for s in self.open.values():
            s.close()  # a kernel's sessions, then the kernel (closing twice is a no-op)
        self.open.clear()


def _call_params(unit: units.OperatorUnit, params: dict[str, Any]) -> dict[str, Any] | None:
    per = per_call_names(unit)
    got = {k: v for k, v in params.items() if k in per}
    return got or None


def _shapes_of(unit: units.OperatorUnit, pt: dict[str, Any], params: dict[str, Any],
               root: Path | None) -> tuple[list[Any], dict[str, Any]] | None:
    """A point's operands as ``ShapeOnly`` stand-ins and its call's parameters, without
    reading or making the data: a capture's array headers (``opframes.operand_shapes``)
    or the seeded operands' shapes. ``None`` for a study's ``workload`` hook (its shapes
    are known once it ran)."""
    from agentsparse.runtime.session import ShapeOnly

    if pt.get("capture"):
        from agentsparse.bridge import opframes
        from agentsparse.bridge.errors import BridgeError

        stem = Path(str(pt["capture"]))
        if not stem.is_absolute() and root is not None:
            stem = root / stem
        try:
            cap = opframes.read(stem)
            k = int(pt.get("call", 0))
            shapes = cap.operand_shapes(k)
            merged = {**cap.manifest["params"], **cap.manifest["calls"][k].get("params", {})}
            cfg = {n: v for n, v in merged.items() if n in unit.per_call}
        except (BridgeError, KeyError, IndexError, OSError):
            return None  # the run itself says what is wrong with the capture
        return ([None if s is None else ShapeOnly(*s) for s in shapes],
                unit.params({**(pt.get("params") or {}), **cfg}))
    if unit.workload is not None:
        return None
    frames, omit = int(pt.get("frames", 4)), list(pt.get("omit", []))
    out: list[Any] = []
    for spec in unit.operands:
        if spec["name"] in omit:
            out.append(None)
            continue
        shape = tuple(frames if d == "frames" else int(params.get(d, d)) for d in spec["shape"])
        out.append(ShapeOnly(shape, np.dtype(params.get(spec["dtype"], spec["dtype"]))))
    return out, params


def preflight(points: list[dict[str, Any]], backend: str, root: Path | None,
              sessions: _Sessions) -> list[str]:
    """Check, before the first point runs, that every point's call fits in the backend's
    memory (``Session.check_fit`` on the session it will run on, and on the golden
    reference's), from the operands' shapes alone. Raises ``SystemExit`` naming the
    points that do not fit; returns the points it could not check (a ``workload`` hook)."""
    from agentsparse import runtime
    from agentsparse.runtime import RuntimeCallError

    st = _study.load(root) if root is not None else None
    by_session: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    unchecked: list[str] = []
    for i, pt in enumerate(points):
        unit = _unit_for(pt["unit"], root)
        params = unit.params(pt.get("params"))
        got = _shapes_of(unit, pt, params, root)
        if got is None:
            unchecked.append(f"point {i} ({unit.name})")
            continue
        shapes, params = got
        for _role, u, prm, ops, _v in _jobs(st, unit, pt, params, shapes, root):
            given = list(ops)
            while given and given[-1] is None:
                given.pop()
            entry = by_session.setdefault(sessions.key(u, prm), (u, prm, []))
            entry[2].append((i, {"operands": given, "params": _call_params(u, prm)}))
    why = []
    for u, prm, calls in by_session.values():
        sess = sessions.get(u, prm)
        golden = runtime.open("golden", u, params=prm) if backend != "golden" else None
        try:
            for s in (sess, golden):
                if s is None:
                    continue
                for i, c in calls:  # each call alone: the session frees between points
                    try:
                        s.check_fit([c])
                    except RuntimeCallError as exc:
                        why.append(f"point {i}: {exc}")
        finally:
            if golden is not None:
                golden.close()
    if why:
        raise SystemExit("the points do not fit in memory (nothing was run):\n  "
                         + "\n  ".join(dict.fromkeys(why)))
    return unchecked


def run_points(points: list[dict[str, Any]], backend: str, root: Path | None,
               options: dict[str, Any], clk_mhz: float | None = None,
               on_point: Callable[[list[dict[str, Any]]], Any] | None = None,
               engines: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run every point (and its baseline) on ``backend`` (``options`` go to
    ``runtime.open``); one result per run. ``clk_mhz``: the kernel clock where the
    backend does not report one (the card: the link's achieved clock).

    Before the first point every call is checked to fit in memory (:func:`preflight`).
    One session per unit and build serves the candidate and the baseline of every point
    (:class:`_Sessions`). ``on_point(runs)`` is called with each point's runs as soon as
    they finish (the callers record there, so a later failure keeps them). ``engines``
    (``{unit: {"n", "pcs", "dispatch"}}``, ``asp harness sim --engines``): that unit's
    runs, its baseline's included, on an engine array of it."""
    from agentsparse import runtime

    runs: list[dict[str, Any]] = []
    st = _study.load(root) if root is not None else None
    sessions = _Sessions(backend, options)
    sessions.engines = dict(engines or {})
    try:
        preflight(points, backend, root, sessions)
        for pt in points:
            unit = _unit_for(pt["unit"], root)
            pt = dict(pt)
            params = unit.params(pt.get("params"))
            call = call_of(unit, pt, params, root)
            if call.cfg:
                params = unit.params({**(pt.get("params") or {}), **call.cfg})
            point_runs = []
            for role, u, prm, operands, variant in _jobs(st, unit, pt, params,
                                                          call.operands, root):
                t0 = time.perf_counter()
                sess = sessions.get(u, prm)
                given = list(operands)
                while given and given[-1] is None:
                    given.pop()
                rb = readback_of(call, u)
                y = sess.call(*given, params=_call_params(u, prm), readback=rb)
                got_rb = dict(sess.last_readback)
                c = sess.counters()
                timing = dict(sess.last_timing)
                if backend != "card":  # host memory: the golden reference needs it now
                    sess.release_staging()
                golden = runtime.open("golden", u, params=prm,
                                      **({"engines": engines[u.name]}
                                         if engines and u.name in engines else {}))
                ref = golden.call(*given, readback=rb)
                want_rb = dict(golden.last_readback)
                golden.close()
                counters = c.get("counters", {})
                resident = judge_readback(got_rb, want_rb)
                exact = bool(np.array_equal(y, ref)) and all(
                    v["bit_exact"] for v in resident.values())
                want = call.expected if role == "candidate" else None
                if want is not None:  # a capture: its expected rows too
                    exact = exact and bool(np.array_equal(y, want))
                frames = (per_frame(c.get("frames"), y, ref, want, call.frames)
                          if pt.get("per_frame", bool(pt.get("capture"))) else [])
                point_runs.append({
                    "unit": u.name, "role": role, "params": dict(pt.get("params") or {}),
                    "frames": frames_of(u, operands, int(pt.get("frames", 4))),
                    "seed": int(pt.get("seed", 0)),
                    "omit": list(pt.get("omit", [])),
                    "elems": call.elems,
                    "useful_bytes": run_useful_bytes(call, role, u, operands),
                    "workload": call.workload, "variant": variant,
                    "clk_mhz": c.get("clk_mhz") or clk_mhz,
                    "bit_exact": exact, "counters": counters, "per_frame": frames,
                    "resident": resident,
                    "engines": c.get("engines"),
                    "engine_array": (dict(engines[u.name]) if engines and u.name in engines
                                     else None),
                    "backend": backend,
                    "point": ({"capture": str(pt["capture"]), "call": int(pt.get("call", 0))}
                              if pt.get("capture") else {}),
                    "timing": timing, "wall_s": time.perf_counter() - t0,
                    # the RTL this run's point ran (an hls point's own generated RTL)
                    "rtl_tools": u.origin_at(prm) if u.origin_at is not None else {},
                    "paired": role == "baseline"})
            runs.extend(point_runs)
            if on_point is not None:
                on_point(point_runs)
    finally:
        sessions.close()
    return runs


def kernel_metrics(r: dict[str, Any], tier: str, beat_bytes: int | None = None
                   ) -> dict[str, Any]:
    """The behaviour metrics of one kernel-level run (module doc) from its counters."""
    c = r["counters"]
    bb = beat_bytes or units.slot_params()["BEAT_BYTES"]
    elems = int(r.get("elems") or r["frames"])
    m: dict[str, Any] = {"bit_exact": r["bit_exact"], "frames": (r["frames"], "count"),
                         "elems": (elems, "count")}
    res = r.get("resident") or {}
    if res:  # written memory judged against the golden image (readback)
        m["resident_bit_exact"] = all(v["bit_exact"] for v in res.values())
        m["resident_bytes_checked"] = (sum(v["bytes"] for v in res.values()), "bytes")
    if not c:
        return m
    cyc = int(c["busy_cycles"])
    beats, reqs = int(c["res_beats_delivered"]), int(c["res_requests"])
    eng = r.get("engines") or []
    if eng:  # an engine array reads through its engines' masters: theirs are the traffic
        beats = sum(int(e["res_beats_delivered"]) for e in eng)
        reqs = sum(int(e["res_requests"]) for e in eng)
    nbytes = beats * bb
    m.update(cycles=cyc, cycles_per_elem=round(cyc / max(1, elems), 4),
             bytes_read=nbytes, requests=reqs,
             beats_per_request=beats / max(1, reqs),
             port_efficiency=beats / cyc if cyc else 0.0,
             occ_mean=(c["res_occ_sum"] / cyc if cyc else 0.0, "requests"),
             occ_max=(c["res_occ_max"], "requests"),
             in_beats=(c["in_beats"], "count"), out_beats=(c["out_beats"], "count"),
             in_bytes=(c["in_beats"] * bb, "bytes"), out_bytes=(c["out_beats"] * bb, "bytes"),
             in_stall_cycles=(c["in_stall_cycles"], "cycles"),
             out_stall_cycles=(c["out_stall_cycles"], "cycles"))
    if r.get("useful_bytes") is not None:
        m["useful_bytes"] = (int(r["useful_bytes"]), "bytes")
    if r.get("clk_mhz") and cyc:
        m["gbps"] = (nbytes * float(r["clk_mhz"]) * 1e-3 / cyc, "GB/s")
    if eng:
        eff = [e["beats_per_active_cycle"] for e in eng if e.get("beats_per_active_cycle")]
        m["engines"] = (len(eng), "count")
        m["engine_active_cycles_max"] = (max(int(e["res_active_cycles"]) for e in eng),
                                         "cycles")
        if eff:
            m["engine_beats_per_active_cycle_min"] = (min(eff), "fraction")
            m["engine_beats_per_active_cycle_max"] = (max(eff), "fraction")
    elif "res_active_cycles" in c:  # OPS2 shells (a legacy OPS1 bitstream has no counter)
        act = int(c["res_active_cycles"])
        m.update(res_active_cycles=(act, "cycles"),
                 active_port_efficiency=(beats / act if act else 0.0, "fraction"),
                 preamble_cycles=(max(0, cyc - act), "cycles"))
    if tier == "fpga":  # wall-clock split: recorded so nobody mistakes it for speed
        if r.get("clk_mhz"):
            m["time_us"] = cyc / float(r["clk_mhz"])
        for k, v in r["timing"].items():
            m[f"wall_{k}"] = (v * 1e6, "us")
    return m


def record(record_dir: Path, runs: list[dict[str, Any]], tier: str, tools: dict[str, str],
           labels: tuple[str | None, str | None], artifacts: list[str] | None = None,
           written: list[dict[str, Any]] | None = None) -> int:
    """Append one record per run and, for a run with per-frame results (a capture point,
    or ``"per_frame": true`` on fastsim), one per frame (params ``frame``, the capture's
    ``frame_<identity>``). Returns the records written."""
    n = 0
    for k, r in enumerate(runs):
        params = {**r["params"], "frames": r["frames"], "seed": r["seed"],
                  **(r.get("point") or {})}
        if r["omit"]:
            params["omit"] = ",".join(r["omit"])
        if r.get("engine_array"):  # asp harness sim --engines: the array it ran on
            ea = r["engine_array"]
            params["engines"] = int(ea["n"])
            if ea.get("pcs"):
                params["engine_pcs"] = ",".join(str(c) for c in ea["pcs"])
            if ea.get("dispatch"):
                params["dispatch"] = ea["dispatch"]
        if r.get("paired") and k:
            prev = runs[k - 1]
            eng_p = {key: params[key] for key in ("engines", "engine_pcs", "dispatch")
                     if key in params}
            params = {**prev["params"], "frames": prev["frames"], "seed": prev["seed"],
                      **(prev.get("point") or {}), **eng_p}
            if prev["omit"]:
                params["omit"] = ",".join(prev["omit"])
        if tier != "fpga":  # the HBM model the kernel simulation ran on (results.md)
            from agentsparse.harness.memory_path.sim.memory import selected_preset

            params["memory"] = selected_preset()
        role = "baseline" if r["role"] == "baseline" else (labels[0] or "candidate")
        note = None if r["bit_exact"] else "NOT bit-exact against the golden model"
        if r.get("resident"):
            bad = [k for k, v in r["resident"].items() if not v["bit_exact"]]
            what = ("resident ranges " + ", ".join(r["resident"]) + " read back after the "
                    "call and compared with golden_resident: "
                    + ("bit-exact" if not bad else "DIFFER in " + ", ".join(bad)))
            note = what if note is None else f"{note}; {what}"
        if tier == "fpga":
            note = ((note + "; ") if note else "") + (
                "wall_* metrics are host wall-clock of one runtime call, not a speed claim")
        variant = r.get("variant") if role == "baseline" else labels[1]
        rtools = {**tools, **(r.get("rtl_tools") or {})}
        rec = results.record(record_dir, link="behaviour", tier=tier, role=role,
                             params=params, metrics=kernel_metrics(r, tier), tools=rtools,
                             ok=r["bit_exact"], unit=r["unit"], harness=HARNESS,
                             artifacts=artifacts, variant=variant, note=note,
                             workload=r.get("workload"))
        results.append(record_dir, rec)
        if written is not None:
            written.append(rec)
        n += 1
        for f in r.get("per_frame") or []:
            fp = {**params, "frame": f["frame"],
                  **{f"frame_{k}": v for k, v in (f.get("identity") or {}).items()}}
            fm = {"bit_exact": f["bit_exact"], "cycles": (f["cycles"], "cycles"),
                  "latency_cycles": (f["latency_cycles"], "cycles"),
                  "requests": f["requests"], "bytes_read": f["bytes_read"],
                  "beats_per_request": f["beats_requested"] / max(1, f["requests"])}
            fnote = ("one frame of a fastsim call: cycles from the previous frame's output to "
                     "this one's; requests and bytes counted in that window")
            frec = results.record(
                record_dir, link="behaviour", tier=tier, role=role, params=fp, metrics=fm,
                tools=rtools, ok=f["bit_exact"], unit=r["unit"], harness=HARNESS,
                artifacts=artifacts, variant=variant, workload=r.get("workload"),
                note=fnote if f["bit_exact"] else fnote + "; NOT bit-exact")
            results.append(record_dir, frec)
            if written is not None:
                written.append(frec)
            n += 1
    return n


class _PointRecorder:
    """``run_points``' ``on_point``: appends each point's records as soon as it ends (a
    later failure, a hang on the card or an interrupt, keeps them)."""

    def __init__(self, record_dir: Path | None, tier: str, tools: dict[str, str],
                 labels: tuple[str | None, str | None], artifacts: list[str]) -> None:
        self.record_dir, self.tier, self.tools = record_dir, tier, tools
        self.labels, self.artifacts = labels, artifacts
        self.n = self.points = 0

    def __call__(self, runs: list[dict[str, Any]]) -> None:
        self.points += 1
        if self.record_dir is not None and runs:
            self.n += record(self.record_dir, runs, self.tier, self.tools, self.labels,
                             self.artifacts)

    def report(self) -> None:
        if self.record_dir is not None and self.n:
            print(f"{self.n} records of {self.points} points appended to "
                  f"{self.record_dir / 'results' / 'records.jsonl'}")


def _points(path: str | None, root: Path | None) -> list[dict[str, Any]]:
    if path:
        return json.loads(Path(path).read_text())
    if root is not None and (root / "harness_points.json").is_file():
        return json.loads((root / "harness_points.json").read_text())
    return list(EXAMPLE_POINTS)


def summary(runs: list[dict[str, Any]]) -> str:
    rows = ["unit              role       bit_exact  elems   cycles   cyc/elem  bytes_read  "
            "params"]
    for r in runs:
        c = r["counters"]
        cyc = c.get("busy_cycles", 0)
        el = int(r.get("elems") or r["frames"])
        beats = (sum(int(e["res_beats_delivered"]) for e in r["engines"]) if r.get("engines")
                 else c.get("res_beats_delivered", 0))
        rd = beats * units.slot_params()["BEAT_BYTES"]
        rows.append(f"{r['unit']:<17} {r['role']:<10} {r['bit_exact']!s:<10} "
                    f"{el:<7} {cyc:<8} {cyc / max(1, el):<9.1f} {rd:<11} "
                    f"{json.dumps({**r['params'], **(r.get('point') or {})})}")
        for k, v in (r.get("resident") or {}).items():
            state = "bit-exact" if v["bit_exact"] else f"DIFFERS from byte {v['first_diff']}"
            rows.append(f"  read back {k}: {v['bytes']} B, {state} against golden_resident")
    return "\n".join(rows)


def sim(args: argparse.Namespace, root: Path | None, labels: tuple[str | None, str | None],
        record_dir: Path | None) -> int:
    from agentsparse.hwtools.sim import provenance

    if getattr(args, "level", None) == "unit":
        return sim_units(args, root, labels, record_dir)
    pts = _points(args.points, root)
    if getattr(args, "unit", None):
        pts = [p for p in pts if p["unit"] in args.unit]
    sets = _study.parse_sets(getattr(args, "set", None))
    if sets:  # --set reaches the points' unit parameters (it was once dropped here)
        mine = [{k: v for k, v in sets.items() if k in _unit_for(p["unit"], root).param_defaults}
                for p in pts]
        pts = [{**p, "params": {**(p.get("params") or {}), **m}}
               for p, m in zip(pts, mine, strict=True)]
        if set(sets) - {k for m in mine for k in m}:
            print(f"asp harness sim: --set {sorted(set(sets) - {k for m in mine for k in m})}: "
                  "no unit of the points has such a parameter")
            return 2
    build_dir = Path(args.build_dir or tempfile.mkdtemp(prefix="asp_op_sim_")).resolve()
    backend = getattr(args, "backend", None) or "sim"
    from .build_options import build_options

    engines, lopts = build_options(args)  # --engines U=N, --engine-pcs, --dispatch, --bind
    if engines and not any(p["unit"] in engines for p in pts):
        print(f"asp harness sim: --engines {sorted(engines)}: no point of that unit")
        return 2
    options: dict[str, Any] = {"build_dir": build_dir}
    if lopts.get("memory"):
        options["memory"] = lopts["memory"]
    # the simulators' versions where a simulator runs; a golden run uses none (before
    # 2026-11-25 it stamped them, and a host without them could not record it). The golden
    # backend is a test-only path: asp harness sim --backend offers sim and fastsim only
    tools = {**(provenance() if backend != "golden" else {}), "backend": backend}
    if root is not None and not getattr(args, "unit", None):
        from . import composite

        st0 = _study.load(root)
        refs = composite.refs(st0, root)
        if refs:  # [harness.kernel]: the points run in the kernel of several studies' units
            why = composite.check(st0, root, refs)
            if why:
                print("asp harness sim: [harness.kernel]: " + "; ".join(why))
                return 2
            options["kernel_units"] = refs
            tools.update(composite.record_tools([units.get(r) if units.STUDY_REF in r
                                                 else _unit_for(r, root) for r in refs]))
    if root is not None and _study.load(root).flavor == "hls":  # generated RTL (flow.hls),
        from agentsparse.flow import hls as flow_hls  # as the regress harness step records

        manifest = flow_hls.read_manifest(build_root(root) / "default")
        if manifest is not None:
            tools.update(flow_hls.record_tools(manifest))
    written = _PointRecorder(record_dir, "sim_rtl", tools, labels, [str(build_dir)])
    try:
        runs = run_points(pts, backend, root, options, on_point=written, engines=engines)
    except BaselineError as exc:
        print(f"asp harness sim: {exc}")
        return 2
    finally:
        written.report()
    print(json.dumps(runs, indent=1, default=str) if args.json else summary(runs))
    return 0 if all(r["bit_exact"] for r in runs) else 1


# ── unit level: the study's own top testbenches against the card memory model ───────────


def _read_traffic(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except FileNotFoundError:
        return []


def _traffic_metrics(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """One testbench's traffic lines folded into record metrics by the flow's rule
    (``flow.tb.fold``; contract harness.md, adopted 2026-11-27): ``cycles`` and ``elems``
    summed over the calls, ``cycles_per_elem`` from the sums, ``latency_cycles`` the
    largest, the traffic metrics as ``report_traffic`` declares them (counts added, or
    weighted by the items with ``per_elem``; each ratio weighted by its denominator, so it
    is the summed beats over the summed denominator: tb.common.traffic_folds), every
    other metric the value the calls agree on. Calls that disagree raise
    ``flow.tb.ReportError``; the flow's own fold of the same calls refuses them first (no
    record). Lines written before 2026-11-27 carry no declaration: they must agree."""
    from agentsparse.flow import tb

    folded, _ = tb.fold([{**line["metrics"], **({tb.FOLD: line["fold"]} if line.get("fold")
                                                else {})} for line in lines])
    out: dict[str, Any] = {k: v for k, v in folded.items()
                           if k not in ("cycles", "elems", "cycles_per_elem")}
    sums = {"cycles": 0, "elems": 0}
    for line in lines:
        for k, v in line["metrics"].items():
            if k in sums:
                sums[k] += int(v)
    out["cycles"] = sums["cycles"]
    out["elems"] = (sums["elems"], "count")
    if sums["elems"]:
        out["cycles_per_elem"] = round(sums["cycles"] / sums["elems"], 4)
    return out


def _run_tb(root: Path, module: str, overrides: dict[str, Any], build: Path
            ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run ``tb/<module>/`` at ``overrides`` (header rendered for the point); returns the
    flow's verdict, the testbench's traffic lines and the point's effective values."""

    from agentsparse.flow import params as flow_params
    from agentsparse.flow import regress, rtl

    st = _study.load(root)
    committed = root / flow_params.HEADER[st.flavor].parent
    gen = committed if not overrides else build / "gen"
    values = flow_params.mirror_check(root, st.flavor, overrides, gen, regen=False)
    incdirs = [gen] + ([committed] if gen != committed else [])
    log = build / "sim" / module / "traffic.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    old = os.environ.get(TRAFFIC_ENV)
    os.environ[TRAFFIC_ENV] = str(log)
    try:
        r = rtl.run_cocotb(root, module, regress.design_sources(root), incdirs, build, values,
                           echo=print)
    finally:
        if old is None:
            os.environ.pop(TRAFFIC_ENV, None)
        else:
            os.environ[TRAFFIC_ENV] = old
    return r, _read_traffic(log), values


def _tb_record(record_dir: Path, unit: str, role: str, variant: str | None,
               r: dict[str, Any], lines: list[dict[str, Any]], params: dict[str, Any],
               build: Path, labels: tuple[str | None, str | None], note: str = ""
               ) -> dict[str, Any]:
    from agentsparse.flow.regress import _sim_versions

    memory = lines[-1]["memory"]
    from agentsparse.hwtools.sim import bench_error_metrics

    metrics = {"bit_exact": bool(r["ok"]), "tests": (r.get("tests", 0), "count"),
               **bench_error_metrics(r), **_traffic_metrics(lines)}
    role = "baseline" if role == "baseline" else (labels[0] or "candidate")
    rec = results.record(
        record_dir, link="behaviour", tier="sim_rtl", role=role,
        params={**params, "memory": memory}, metrics=metrics, tools=_sim_versions(),
        ok=bool(r["ok"]), unit=unit, harness=HARNESS,
        artifacts=[str(build / "sim" / unit / "results.xml"),
                   str(build / "sim" / unit / "traffic.jsonl")],
        variant=variant if role == "baseline" else labels[1],
        note=("unit level: tb/" + unit + f"/test_{unit}.py in OperatorUnitEnv on {memory}; "
              + (note or "") + ("" if r["ok"] else "; NOT bit-exact")).strip("; "))
    results.append(record_dir, rec)
    return rec


def _check_lines(unit: str, lines: list[dict[str, Any]]) -> str | None:
    if not lines:
        return (f"tb/{unit}/test_{unit}.py reported no traffic: call "
                "agentsparse.harness.operator.tb.common.report_traffic(env, cycles, "
                "elems=...) in the test that runs the point, with an OperandMemory")
    mems = {ln["memory"] for ln in lines}
    if FIXED_MEMORY in mems:
        return (f"tb/{unit}/test_{unit}.py reported traffic from a FixedMemory, which is no "
                "card model: run the point on OperandMemory (a card preset), e.g. the "
                "testbench's memory parameter set to a preset")
    if len(mems) > 1:
        return f"tb/{unit}/test_{unit}.py reported traffic on several presets {sorted(mems)}"
    return None


def sim_units(args: argparse.Namespace, root: Path | None,
              labels: tuple[str | None, str | None], record_dir: Path | None) -> int:
    """``asp harness sim --level unit`` (module doc)."""
    from agentsparse.flow import params as flow_params

    if root is None:
        print("asp harness sim --level unit: run inside a study (its tb/<unit>/ testbenches)")
        return 2
    st = _study.load(root)
    all_units = units.study_units(st)
    chosen = list(args.unit or all_units)
    unknown = [u for u in chosen if u not in all_units]
    if unknown:
        print(f"asp harness sim: --unit {unknown}: not a unit of this study ({all_units})")
        return 2
    overrides = _study.parse_sets(getattr(args, "set", None))
    point = flow_params.point_name(overrides)
    build = Path(args.build_dir).resolve() if args.build_dir else build_root(root) / point
    build = build / "harness_unit"
    with_baseline = not getattr(args, "no_baseline", False)
    status = 0
    rows = []
    for u in chosen:
        tb = root / "tb" / u / f"test_{u}.py"
        if not tb.is_file():
            print(f"asp harness sim: no testbench {tb.relative_to(root)} for unit {u}")
            return 2
        residents: list[str] = []
        # no descriptor: the traffic the testbench measures decides below
        with contextlib.suppress(FileNotFoundError, AttributeError):
            residents = resident_operands(units.from_study(root, u))
        r, lines, values = _run_tb(root, u, overrides, build)
        if r.get("report_error"):  # the bench's report() calls, not the design: no record
            print(f"asp harness sim: {r['error']} (no record: a bench error, not the design's)")
            return 2
        why = _check_lines(u, lines)
        if why:
            print(f"asp harness sim: {why}")
            return 2
        if not residents and float(_traffic_metrics(lines).get("bytes_read", (0,))[0]) > 0:
            residents = ["(reads measured by the testbench)"]
        plan = None
        if with_baseline:
            try:
                plan = baseline_plan(st, u, values, residents)
            except BaselineError as exc:
                if record_dir is not None:
                    _tb_record(record_dir, u, "candidate", None, r, lines, values, build,
                               labels)
                print(f"asp harness sim: {exc}")
                return 2
        recs = []
        if record_dir is not None:
            recs.append(_tb_record(record_dir, u, "candidate", None, r, lines, values, build,
                                   labels))
        rows.append((u, "candidate", r, lines))
        status |= 0 if r["ok"] else 1
        if plan is None or plan["mode"] == "passthrough":
            continue  # the pass-through has no testbench of the study: nothing to run
        if plan["mode"] == "params":
            try:
                at = flow_params.baseline_overrides(overrides, st.baseline_params, values)
            except flow_params.ParamError as exc:
                print(f"asp harness sim: {exc}")
                return 2
            bunit, bbuild = u, build_root(root) / flow_params.point_name(at) / "harness_unit"
            note = (f"baseline: this unit at {st.baseline_params} (study.toml [baseline]), "
                    f"run at {flow_params.point_name(at)}; recorded with the candidate "
                    "point's parameters")
        else:
            bunit, at, bbuild = plan["unit"], overrides, build
            note = f"baseline: unit {bunit} ([harness] baseline) at the candidate's point"
            if not (root / "tb" / bunit / f"test_{bunit}.py").is_file():
                print(f"asp harness sim: baseline unit {bunit} has no tb/{bunit}/ testbench")
                return 2
        if args.build_dir:
            bbuild = build / f"baseline_{flow_params.point_name(at)}"
        br, blines, _ = _run_tb(root, bunit, at, bbuild)
        if br.get("report_error"):
            print(f"asp harness sim: baseline: {br['error']} (no record: a bench error)")
            return 2
        why = _check_lines(bunit, blines)
        if why:
            print(f"asp harness sim: baseline: {why}")
            return 2
        if record_dir is not None:
            recs.append(_tb_record(record_dir, bunit, "baseline", plan["variant"], br, blines,
                                   values, bbuild, labels, note))
        rows.append((bunit, "baseline", br, blines))
        status |= 0 if br["ok"] else 1
    print("unit                   role       bit_exact  memory           cycles     cyc/elem   "
          "bytes_read  requests")
    for u, role, r, lines in rows:
        m = _traffic_metrics(lines)
        val = {k: (v[0] if isinstance(v, tuple) else v) for k, v in m.items()}
        print(f"{u:<22} {role:<10} {bool(r['ok'])!s:<10} {lines[-1]['memory']:<16} "
              f"{val['cycles']:<10} {val.get('cycles_per_elem', 0):<10} "
              f"{val.get('bytes_read', 0):<11} {val.get('requests', 0)}")
    if record_dir is not None and rows:
        print(f"{len(rows)} records appended to {record_dir / 'results' / 'records.jsonl'}")
    return status


def init(sd: Path, unit: str | None, kind: str = "passthrough",
         flavor: str | None = None, writes: bool = False) -> int:
    from . import starter

    st = _study.load(sd)
    unit = unit or re.sub(r"[^a-z0-9_]", "_", st.name.lower())
    flavor = flavor or st.flavor
    if flavor == "hls" and (kind != "frame" or st.flavor != "hls"):
        print("asp harness init: --flavor hls writes the frame unit in C++ (--starter frame) "
              "into an hls study (asp new DIR --flavor hls --harness operator)"
              + ("" if st.flavor == "hls" else f"; this study's flavor is {st.flavor}"))
        return 2
    if writes and flavor != "hls":
        print("asp harness init: --writes is the HLS frame unit's write variant (--starter "
              "frame --flavor hls)")
        return 2
    out = starter.init(sd, unit, kind)
    if flavor == "hls":
        from . import hls as op_hls

        conv = op_hls.frame(sd, unit, writes=writes)
        for rel in conv["removed"]:
            print(f"removed {rel} (the RTL frame unit; its C++ form replaces it)")
        out["written"] = [w for w in out["written"]
                          if Path(w).exists()] + [str(sd / r) for r in conv["written"]]
    for path in out["removed"]:
        print(f"removed {path} (the template's worked example)")
    for path in out["written"]:
        print(f"wrote {path}")
    for path in out["kept"]:
        print(f"kept  {path} (exists)")
    if out["adopted"]:
        print(f"unit {unit} adopted into the operator slot (study units: {out['units']}). "
              "Move its testbench to agentsparse.harness.operator.tb.common "
              "(OperatorUnitEnv, OperandMemory) and report each point's traffic with "
              "report_traffic; then: asp harness sim --level unit")
    elif kind == "frame" and flavor == "hls":
        print(f"next: asp regress --regen --through hls   (Vitis generates {unit}'s RTL), "
              "then asp regress --through harness   (the generated RTL in its wrapper, the "
              "whole kernel on fastsim; the operator runtime takes the generated files "
              "itself)")
    elif kind == "frame":
        print(f"next: asp regress --through harness   (unit {unit}: golden, lint, its "
              "testbenches with the property files live, asp prove, then the whole kernel on "
              "fastsim over harness_points.json: random and captured frames, each with its "
              "dense baseline, a record per call and per frame)")
    else:
        print(f"next: asp regress --through sim_rtl; asp harness sim   (unit {unit} and its "
              "baseline in the operator shell)")
    if kind == "frame" and not out["adopted"]:
        print(f"note: the frame starter's {unit} is a worked unit, a paged dot product (the "
              "scoring step of attention); its golden model, captures (captures/"
              f"{unit}_*, model/make_capture.py) and harness_points.json drive that unit. For "
              "a unit that is not a dot product, replace them with your own (golden model "
              "first) before recording anything")
    return 0


def kernel_point(args: argparse.Namespace, root: Path | None
                 ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """The point a kernel is packaged at: ``(shell overrides, requested study parameters,
    the study's effective values)``. ``--set`` names a parameter of the operator slot
    (``model/config.py`` of this harness: ``CLK_MHZ``, ...) or of the study's
    ``model/config.py``; ``ASP_PARAMS`` names study parameters as well. Any other name, or
    a parameter a call carries at run time (``PER_CALL``: the bitstream does not fix it),
    is an error (``--set`` was once dropped here and the base point packaged)."""
    from agentsparse.flow import params as flow_params

    from .model import config as slot_config

    sets = _study.parse_sets(getattr(args, "set", None))
    has_cfg = root is not None and (root / flow_params.CONFIG_REL).is_file()
    study_names = set(flow_params.load_config(root).PARAMS) if has_cfg else set()
    unknown = sorted(set(sets) - set(slot_config.PARAMS) - study_names)
    if unknown:
        raise SystemExit(f"--set {unknown}: neither an operator slot parameter "
                         f"({', '.join(sorted(slot_config.PARAMS))}) nor a study parameter"
                         + (f" (model/config.py: {', '.join(sorted(study_names))})"
                            if study_names else " (no study model/config.py here)"))
    both = sorted(set(sets) & set(slot_config.PARAMS) & study_names)
    if both:  # one value cannot be meant for two places
        raise SystemExit(f"--set {both}: both an operator slot parameter and a study "
                         "parameter of model/config.py; rename the study's")
    shell = {k: v for k, v in sets.items() if k in slot_config.PARAMS}
    if not has_cfg:
        return shell, {}, None
    assert root is not None
    try:
        env = flow_params.env_params()
    except flow_params.ParamError as exc:
        raise SystemExit(str(exc)) from None
    requested = {**{k: v for k, v in env.items() if k in study_names},
                 **{k: v for k, v in sets.items() if k in study_names}}
    derived = sorted(set(requested) & set(flow_params.derived_names(root)))
    if derived:
        raise SystemExit(f"--set / ASP_PARAMS {derived}: computed by derive() in "
                         "model/config.py from other parameters; set those instead (a value "
                         "set here would package a design inconsistent with its own "
                         "derivation)")
    try:
        values = flow_params.effective(root, {k: v for k, v in sets.items()
                                              if k in study_names})
    except flow_params.ParamError as exc:
        raise SystemExit(str(exc)) from None
    calls = [k for k in flow_params.per_call(root, values) if k in requested]
    if calls:
        raise SystemExit(f"--set {calls}: carried per call at run time (PER_CALL in "
                         "model/config.py), not fixed by the bitstream: give it to the call, "
                         "not to the build")
    try:  # the study's own generated headers (a broken declaration: a plain refusal)
        gen = flow_params.gen_header_check(root, values)
    except flow_params.ParamError as exc:
        raise SystemExit(f"asp deploy build: {exc}") from None
    if gen:
        raise SystemExit("asp deploy build: " + "; ".join(gen))
    return shell, requested, values


def check_packaged(prep: dict[str, Any], expected: dict[str, dict[str, Any]]) -> None:
    """The packaged ``params.svh`` (the first on the kernel's include path, as the
    packager and Vivado resolve it) holds every build parameter of every study unit at the
    value the build names, or the build stops: a header at another point is a wrong
    design packaged under the requested point's name."""
    from agentsparse.flow import params as flow_params

    name = flow_params.HEADER["rtl"].name
    header = next((Path(d) / name for d in str(prep.get("include_dir", "")).split(",")
                   if d and (Path(d) / name).is_file()), None)
    if header is None or not expected:
        return
    defined = dict(re.findall(r"^\s*`define[ \t]+(\w+)[ \t]+(.*?)\s*$", header.read_text(),
                              re.M))
    wrong = [f"{u}: {k} is {defined[k]} in the packaged header, the build's point has "
             f"{flow_params._literal(v)}"
             for u, want in expected.items() for k, v in want.items()
             if k in defined and defined[k] != flow_params._literal(v)]
    if wrong:
        (Path(prep["build_dir"]) / "build.json").unlink(missing_ok=True)  # names no build
        raise SystemExit(f"asp deploy build: {header} does not hold the point being built: "
                         + "; ".join(wrong) + " (a stale committed header: `asp regress "
                         "--regen`; a point: --set NAME=VALUE renders its own)")


def _one_header_dir(dirs: list[Path]) -> list[Path]:
    """A unit's include directories with the point's rendered header first
    (``OperatorUnit.headers``: ``[rendered, committed gen]``) as one directory: the
    committed directory's other headers copied beside the rendered one. The packager takes
    every header of every include directory, and the committed ``params.svh`` it shadows
    is at another point by design (``fpga.build.merge_headers`` refuses such a pair)."""
    if len(dirs) < 2:
        return list(dirs)
    from agentsparse.flow import params as flow_params

    first = Path(dirs[0])
    rendered = flow_params.HEADER["rtl"].name
    for old in first.iterdir():  # an earlier build's copies are never packaged again
        if old.is_file() and old.name != rendered:
            old.unlink()
    for d in dirs[1:]:
        for h in sorted(Path(d).glob("*.svh")) + sorted(Path(d).glob("*.vh")):
            if not (first / h.name).exists():
                (first / h.name).write_text(h.read_text())
    return [first]


def prepare_kernel(args: argparse.Namespace, root: Path | None, bdir: Path) -> dict[str, Any]:
    """The kernel ``asp deploy build`` packages (its sources, headers and build.json in
    ``bdir``), from the same arguments; ``asp fit`` places and routes this kernel. The
    study's units are packaged at the point ``--set`` / ``ASP_PARAMS`` name
    (:func:`kernel_point`): their header rendered for it, ``build.json`` naming it
    (``study_params``, ``point``, ``unit_params``), checked (:func:`check_packaged`)."""
    from agentsparse.flow import params as flow_params

    from .build_options import build_options
    from .fpga import build

    shell_over, requested, values = kernel_point(args, root)
    # the built-in units, op_dense_small left out on request (--no-dense-small)
    unit_names = [u for u in kernel.BUILTIN_UNITS
                  if not (u == "op_dense_small" and getattr(args, "no_dense_small", False))]
    extra: list[str] = list(getattr(args, "src", None) or [])
    includes: list[str] = []
    groups: list[tuple[str, list[Path], list[Path]]] = []  # per study unit, for headers
    described: dict[str, Any] = {}
    at_point: dict[str, dict[str, Any]] = {}  # this study's units: their build values
    if root is not None:
        from . import composite

        st = _study.load(root)
        # --unit, else [harness.kernel] units (several studies: composite.py), else every
        # unit of a study that lists [study] units, else [harness] unit
        listed = (st.raw.get("study") or {}).get("units")
        given = getattr(args, "unit", None)
        names = [composite.absolute(n, root) for n in given] if given else (
            composite.refs(st, root) or (
                units.study_units(st) if listed else
                [st.harness["unit"]] if st.harness.get("unit") else []))
        if not given and composite.declared(st).get("units"):
            why = composite.check(st, root, names)
            if why:
                raise SystemExit("[harness.kernel]: " + "; ".join(why))
            described = composite.describe(st, root)
        for name in names:
            if name in unit_names:
                continue
            u = _unit_for(name, root)
            unit_names.append(u.name)
            srcs, incs = list(u.sources), list(u.include_dirs)
            mine = u.root is not None and Path(u.root).resolve() == Path(root).resolve()
            if mine and values is not None and u.build_keys:
                up = {k: values[k] for k in u.build_keys if k in values}
                moved = sorted(k for k in requested if k in u.build_keys)
                if moved and u.headers is None:
                    raise SystemExit(f"unit {u.name}: its descriptor declares its own PARAMS, "
                                     f"so its header cannot be rendered at {moved}")
                if u.headers is not None:
                    incs = _one_header_dir(u.headers(bdir / "study_gen" / u.name, up))
                srcs = u.sources_for(up)
                at_point[u.name] = up
                if root is not None:  # marked generated headers outside hw/rtl/gen it reads
                    gen_dir = (Path(root) / flow_params.HEADER["rtl"].parent).resolve()
                    # the study's own hardware files: never the build directory's copies
                    # (a build directory inside the study is the default)
                    mine_dir = (Path(root) / "hw").resolve()
                    marked = [h for h in flow_params.included_headers(srcs, incs)
                              if h.is_relative_to(mine_dir) and not h.is_relative_to(gen_dir)
                              and h.name not in flow_params.SLOT_HEADERS
                              and flow_params.generated_header(h)]
                    try:
                        bad = flow_params.gen_header_check(root, values, marked)
                    except flow_params.ParamError as exc:
                        raise SystemExit(str(exc)) from None
                    if bad:
                        raise SystemExit("asp deploy build: " + "; ".join(bad))
            extra += [str(s) for s in srcs if str(s) not in extra]
            includes += [str(i) for i in incs if str(i) not in includes]
            groups.append((f"{u.name} ({u.root})", [Path(i) for i in incs],
                           [Path(s) for s in srcs]))
        if len({lb.partition(" (")[2] for lb, _, _ in groups}) > 1:
            if requested:  # the merged include path cannot be checked against one point
                raise SystemExit(f"study parameters {sorted(requested)} (--set / ASP_PARAMS) "
                                 "with a kernel of several studies' units: not supported; "
                                 "package each point from its own study")
            # units of several studies: one include path, each header as its unit means it
            from . import headers
            from .model import config as slot_config

            shell = bdir / "kernel_inc" / "shell"
            slot_config.emit(shell, None)
            includes = [str(i) for i in headers.merge(bdir / "kernel_inc" / "units", groups,
                                                      shell=shell)]
    regs = {n: units.registration(units.get(n)) for n in unit_names
            if n not in kernel.BUILTIN_UNITS}
    engines, lopts = build_options(args)
    prep = build.prepare(bdir, units=unit_names, extra_sources=extra, include_dirs=includes,
                         overrides=shell_over or None,
                         soft_reset=bool(getattr(args, "soft_reset", False)),
                         study_units={n: r for n, r in regs.items() if r} or None,
                         engines=engines, link_options=lopts,
                         sequencer=bool(getattr(args, "sequencer", False)),
                         unit_values=at_point or None,
                         study_params=requested or None)
    check_packaged(prep, at_point)
    declared = flow_params.gen_depends(root) if root is not None and requested else None
    if declared:  # the study's own statements the point was let through on (not checked)
        prep["gen_declared"] = declared
    if described:  # the declaration, the driving study and the pins (composite.py)
        prep["kernel"] = described
    if declared or described:
        (Path(prep["build_dir"]) / "build.json").write_text(
            json.dumps(prep, indent=1, default=list))
    return prep


def deploy_build(args: argparse.Namespace, root: Path | None, bdir: Path) -> int:
    from .fpga import build

    prep = prepare_kernel(args, root, bdir)
    unit_names = prep["units"]
    print(f"kernel {prep['name']}: units {unit_names} (UNIT_SEL = index)"
          + (f"; engines {prep['engines']}" if "engines" in prep else "")
          + ("; sequencer" if "sequencer" in prep else ""))
    pkg = build.package_xo(prep)
    if not pkg.get("ok"):
        print(json.dumps(pkg, indent=1))
        return 0 if pkg.get("ok") is None else 1
    if getattr(args, "package_only", False):  # link readiness: the script, not the link
        from agentsparse.harness.memory_path.fpga import build as mp_build

        tools = mp_build.vendor_paths()
        script = Path(prep["build_dir"]) / "link.sh"
        if tools.get("vitis_settings") and tools.get("platform"):
            script.write_text(mp_build.link_script(prep, tools))
            script.chmod(0o755)
        print(json.dumps({k: pkg.get(k) for k in ("ok", "xo")}, indent=1, default=str))
        print(f"packaged; no link started. To link: the same command without --package-only "
              f"(packages again, then the detached link), or `setsid {script}` (this .xo)")
        return 0
    link = build.start_link(prep, detach=not args.wait)
    print(json.dumps(link, indent=1, default=str))
    return 0 if link.get("ok") else 1


def deploy_run(args: argparse.Namespace, root: Path | None, bdir: Path,
               labels: tuple[str | None, str | None], record_dir: Path | None) -> int:
    from agentsparse.hwtools import xrt

    xclbin = Path(args.xclbin or bdir / f"{kernel.NAME}.xclbin")
    if not xclbin.exists():
        raise SystemExit(f"no bitstream at {xclbin}")
    pts = _points(args.points, root)
    # the clock the kernel runs at: the link's achieved clock (a timing miss scales it)
    clk = args.clk_mhz if getattr(args, "clk_mhz", None) else None
    if clk is None:
        try:
            from .fpga import build as op_build  # also records it in build.json

            clk = op_build.status(xclbin.parent).get("achieved_mhz")
        except (OSError, ValueError, KeyError):
            clk = None
    if clk is None and xclbin.with_name("build.json").is_file():
        clk = json.loads(xclbin.with_name("build.json").read_text()).get("clk_mhz")
    opts: dict[str, Any] = {"xclbin": str(xclbin), "card": args.card}
    if getattr(args, "lock", None) is not None:
        opts["lock"] = args.lock
    from datetime import datetime

    from agentsparse.results.card_identity import card_identity

    # what ran, as the engine-run records say it: path, sha256, UUIDs, build name
    tools = {"xrt": xrt.check().get("version") or "unknown",
             **card_identity(xclbin, started=datetime.now().astimezone())}
    if clk:
        tools["clk_mhz"] = str(clk)
    written = _PointRecorder(record_dir, "fpga", tools, labels, [str(xclbin)])
    try:
        runs = run_points(pts, "card", root, opts, clk_mhz=float(clk) if clk else None,
                          on_point=written)
    except BaselineError as exc:
        print(f"asp deploy run: {exc}")
        return 2
    finally:
        written.report()
    print(json.dumps(runs, indent=1, default=str) if args.json else summary(runs))
    return 0 if all(r["bit_exact"] for r in runs) else 1
