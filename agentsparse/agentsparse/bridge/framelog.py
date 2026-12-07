"""Raw frame logs: what a foreign simulation of an operator unit saw and produced, frame by
frame, checked against the unit's golden model (format ``asp-frame-log`` 1,
``docs/operator-frames.md``, section "Raw frame logs").

A capture (:mod:`.opframes`) is written by our tools from a model run. A frame log is
written by somebody else's simulation that runs the unit inside its own dataflow (a C++
or HLS C simulation with the Verilated unit, ``asp export cmodel``): it appends, per frame,
the input row the unit received and the output row it returned, and names the resident
image the frames read. Two files and the image:

``<stem>.framelog.json`` (written once, by hand or by the simulation)::

    {"format": "asp-frame-log", "version": "1", "unit": "op_spa",
     "records": "frames.bin",           # or an .npz with arrays "stream" and "out"
     "in_row_bytes": 576, "out_row_bytes": 4224,
     "resident": {"kv_image": "kv_image.bin"},
     "params": {"DENSE": 0},            # optional: the call's parameters
     "calls": [{"frames": [0, 128], "params": {}}],  # optional: default one call
     "writer": "host_task C simulation"}             # optional, kept as given

``frames.bin``: the records back to back, each the ``in_row_bytes`` of one input frame (its
stream bytes, whole beats: for op_spa the descriptor and the queries) followed by the
``out_row_bytes`` of its output frame, in output order. A C++ writer needs one ``fwrite``
of each per frame. A resident operand is a raw file (the unit's memory image of that
operand, its bytes as the unit addresses them, read as the signature's dtype, or
``{"path", "dtype", "shape"}``) or an ``.npy`` (the operand as the golden model takes
it). Paths are relative to the manifest.

:func:`check` runs ``golden(stream, *resident, **params)`` once per call and compares every
frame's logged output row with the golden row, padded to whole beats as the shell writes
it; ``asp bridge frames check <stem>.framelog.json`` prints the result (exit 1 on any
difference). The input row given to the golden is the logged row cut to the stream
operand's row bytes when the signature fixes them (its last shape entry resolves to a
number), else the whole logged row.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BridgeError

FORMAT = "asp-frame-log"
VERSION = "1"
SUFFIX = ".framelog.json"
REQUIRED = ("format", "version", "unit", "records", "in_row_bytes", "out_row_bytes")


def is_log(path: str | Path) -> bool:
    """``path`` names a frame log (its manifest, by suffix or by its ``format``)."""
    p = Path(path)
    if p.name.endswith(SUFFIX):
        return True
    if p.suffix == ".json" and p.is_file():
        try:
            return json.loads(p.read_text()).get("format") == FORMAT
        except (OSError, ValueError, AttributeError):
            return False
    return Path(str(p) + SUFFIX).is_file()


def manifest_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix == ".json":
        return p
    return Path(str(p) + SUFFIX)


@dataclass
class FrameLog:
    manifest: dict[str, Any]
    path: Path
    stream: np.ndarray  # uint8 [frames, in_row_bytes]
    out: np.ndarray  # uint8 [frames, out_row_bytes]
    resident: dict[str, Path | dict[str, Any]] = field(default_factory=dict)

    @property
    def unit(self) -> str:
        return str(self.manifest["unit"])

    @property
    def n_frames(self) -> int:
        return int(self.stream.shape[0])

    def calls(self) -> list[dict[str, Any]]:
        """``[{"frames": [lo, hi], "params": {...}}]``: the manifest's calls, else one."""
        calls = self.manifest.get("calls") or [{"frames": [0, self.n_frames]}]
        return [{"frames": [int(c["frames"][0]), int(c["frames"][1])],
                 "params": {**(self.manifest.get("params") or {}), **(c.get("params") or {})}}
                for c in calls]


def _rel(base: Path, p: str) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else base / q


def read(path: str | Path) -> FrameLog:
    """The frame log whose manifest is ``path`` (or ``<path>.framelog.json``), validated;
    raises :class:`BridgeError` naming every problem."""
    mpath = manifest_path(path)
    if not mpath.is_file():
        raise BridgeError(f"no frame log manifest at {mpath}")
    try:
        m = json.loads(mpath.read_text())
    except ValueError as exc:
        raise BridgeError(f"{mpath}: not JSON ({exc})") from None
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise BridgeError(f"{mpath}: manifest lacks {missing}")
    if m["format"] != FORMAT or str(m["version"]).split(".")[0] != VERSION:
        raise BridgeError(f"{mpath}: format {m['format']!r} {m['version']}, this reader "
                          f"reads {FORMAT} {VERSION}")
    nin, nout = int(m["in_row_bytes"]), int(m["out_row_bytes"])
    if nin <= 0 or nout <= 0:
        raise BridgeError(f"{mpath}: in_row_bytes and out_row_bytes must be positive")
    rec = _rel(mpath.parent, str(m["records"]))
    if not rec.is_file():
        raise BridgeError(f"{mpath}: records file {rec} not found")
    if rec.suffix == ".npz":
        with np.load(rec, allow_pickle=False) as z:
            if "stream" not in z or "out" not in z:
                raise BridgeError(f"{rec}: needs arrays 'stream' and 'out'")
            stream = np.ascontiguousarray(z["stream"]).view(np.uint8).reshape(len(z["stream"]), -1)
            out = np.ascontiguousarray(z["out"]).view(np.uint8).reshape(len(z["out"]), -1)
        if stream.shape[1] != nin or out.shape[1] != nout or len(stream) != len(out):
            raise BridgeError(f"{rec}: stream {stream.shape} and out {out.shape} rows, manifest "
                              f"{nin} and {nout} bytes per row")
    else:
        raw = np.fromfile(rec, dtype=np.uint8)
        size = nin + nout
        if raw.size % size:
            raise BridgeError(f"{rec}: {raw.size} bytes is not a whole number of "
                              f"{size}-byte records ({nin} in + {nout} out): truncated?")
        recs = raw.reshape(-1, size)
        stream, out = recs[:, :nin], recs[:, nin:]
    n = len(stream)
    if "frames" in m and int(m["frames"]) != n:
        raise BridgeError(f"{mpath}: manifest says {m['frames']} frames, the records hold {n}")
    res: dict[str, Path | dict[str, Any]] = {}
    for name, spec in (m.get("resident") or {}).items():
        if isinstance(spec, str):
            res[name] = _rel(mpath.parent, spec)
        elif isinstance(spec, dict) and "path" in spec:
            res[name] = {**spec, "path": _rel(mpath.parent, str(spec["path"]))}
        else:
            raise BridgeError(f"{mpath}: resident {name!r}: a path or {{path, dtype, shape}}")
        p = res[name] if isinstance(res[name], Path) else res[name]["path"]
        if not Path(p).is_file():
            raise BridgeError(f"{mpath}: resident {name!r}: {p} not found")
    covered = 0
    for k, c in enumerate(m.get("calls") or []):
        lo, hi = (c.get("frames") or [None, None])[:2]
        if lo != covered or not isinstance(hi, int) or hi < lo:
            raise BridgeError(f"{mpath}: call {k}: frames {c.get('frames')} do not continue "
                              f"at {covered}")
        covered = hi
    if m.get("calls") and covered != n:
        raise BridgeError(f"{mpath}: the calls cover {covered} of {n} frames")
    return FrameLog(m, mpath, stream, out, res)


def _resident_array(spec: Path | dict[str, Any], op: dict[str, Any],
                    params: dict[str, Any]) -> np.ndarray:
    if isinstance(spec, Path):
        spec = {"path": spec}
    path = Path(spec["path"])
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    dt = str(spec.get("dtype") or params.get(str(op["dtype"]), op["dtype"])).split("|")[0]
    a = np.fromfile(path, dtype=np.dtype(dt))
    if spec.get("shape"):
        a = a.reshape([int(params.get(s, s)) for s in spec["shape"]])
    return a


def _row_bytes(spec: dict[str, Any], params: dict[str, Any]) -> int | None:
    """Bytes of one stream row the signature fixes (its last shape entry a number, or a
    parameter or product of parameters with values), else None."""
    last = spec["shape"][-1]
    dt = str(params.get(str(spec["dtype"]), spec["dtype"])).split("|")[0]
    try:
        n = last if isinstance(last, int) else math.prod(
            int(params[t.strip()]) if not t.strip().isdigit() else int(t)
            for t in str(last).split("*"))
    except (KeyError, ValueError, TypeError):
        return None
    return int(n) * np.dtype(dt).itemsize


def _kw(fn: Callable[..., Any], params: dict[str, Any]) -> dict[str, Any]:
    import inspect

    sig = inspect.signature(fn)
    if any(q.kind is q.VAR_KEYWORD for q in sig.parameters.values()):
        return dict(params)
    return {k: v for k, v in params.items() if k in sig.parameters}


def check(log: FrameLog, unit: Any, beat_bytes: int | None = None) -> dict[str, Any]:
    """Every frame's logged output row against ``unit``'s golden model (an
    :class:`~agentsparse.harness.operator.units.OperatorUnit`): ``{"frames", "equal",
    "mismatched", "first": [{"frame", "call", "byte", "golden", "logged"}, ...]}``."""
    from agentsparse.harness.operator import units
    from agentsparse.runtime import layout

    beat = int(beat_bytes or log.manifest.get("beat_bytes") or
               units.slot_params()["BEAT_BYTES"])
    stream_spec = next(o for o in unit.operands if o["role"] == "stream")
    bad: list[dict[str, Any]] = []
    for k, call in enumerate(log.calls()):
        lo, hi = call["frames"]
        known = {kk: v for kk, v in call["params"].items() if kk in unit.param_defaults}
        unknown = sorted(set(call["params"]) - set(unit.param_defaults))
        if unknown:
            raise BridgeError(f"call {k}: parameters {unknown} are not {unit.name}'s "
                              f"(known: {sorted(unit.param_defaults)})")
        up = unit.params(known)
        if unit.derive is not None:
            up = {**up, **{kk: v for kk, v in unit.derive(dict(up)).items() if kk not in up}}
        rb = _row_bytes(stream_spec, up)
        if rb is not None and rb > log.stream.shape[1]:
            raise BridgeError(f"{unit.name}'s stream row is {rb} bytes; the log's in rows "
                              f"are {log.stream.shape[1]}")
        dt = np.dtype(str(up.get(str(stream_spec["dtype"]), stream_spec["dtype"]))
                      .split("|")[0])
        x = np.ascontiguousarray(log.stream[lo:hi, :rb]).view(dt)
        ops: list[Any] = []
        for spec in unit.operands:
            if spec["role"] == "stream":
                ops.append(x)
            elif spec["name"] in log.resident:
                ops.append(_resident_array(log.resident[spec["name"]], spec, up))
            elif spec.get("optional"):
                ops.append(None)
            else:
                raise BridgeError(f"the log names no resident {spec['name']!r} of {unit.name} "
                                  f"(resident: {sorted(log.resident)})")
        while ops and ops[-1] is None:
            ops.pop()
        y = unit.golden(*ops, **_kw(unit.golden, up))
        y = np.asarray(y["out"] if isinstance(y, dict) else y)
        out_dt = str(unit.out["dtype"])
        y = y.astype(np.dtype(str(up.get(out_dt, out_dt)).split("|")[0]), copy=False)
        if len(y) != hi - lo:
            raise BridgeError(f"call {k}: the golden model gave {len(y)} rows for "
                              f"{hi - lo} frames")
        for i in range(hi - lo):
            row = layout.to_bytes(y[i:i + 1], unit.out.get("layout", "row"), beat)
            got = log.out[lo + i]
            if len(row) != len(got):
                raise BridgeError(f"frame {lo + i}: the golden row is {len(row)} bytes "
                                  f"(padded to {beat}-byte beats), the log's out rows "
                                  f"{len(got)}")
            if not np.array_equal(np.frombuffer(row, dtype=np.uint8), got):
                j = int(np.flatnonzero(np.frombuffer(row, dtype=np.uint8) != got)[0])
                bad.append({"frame": lo + i, "call": k, "byte": j, "golden": int(row[j]),
                            "logged": int(got[j])})
    return {"log": str(log.path), "unit": unit.name, "frames": log.n_frames,
            "equal": log.n_frames - len(bad), "mismatched": len(bad), "first": bad[:5]}


def write(stem: str | Path, *, unit: str, stream: Any, out: Any,
          resident: dict[str, str | Path], params: dict[str, Any] | None = None,
          calls: Sequence[dict[str, Any]] | None = None, writer: str | None = None
          ) -> Path:
    """The reference writer: ``stream`` and ``out`` as uint8 rows (one per frame, whole
    beats), ``resident`` operand name -> an existing file (relative paths are kept as
    given, relative to the manifest). Writes ``<stem>.framelog.json`` and
    ``<stem>.frames.bin``; returns the manifest's path (read back and validated)."""
    s = np.ascontiguousarray(np.asarray(stream, dtype=np.uint8))
    o = np.ascontiguousarray(np.asarray(out, dtype=np.uint8))
    if s.ndim != 2 or o.ndim != 2 or len(s) != len(o):
        raise BridgeError(f"stream {s.shape} and out {o.shape}: one row of each per frame")
    mpath = Path(str(stem) + SUFFIX)
    rec = Path(str(stem) + ".frames.bin")
    mpath.parent.mkdir(parents=True, exist_ok=True)
    np.concatenate([s, o], axis=1).tofile(rec)
    m = {"format": FORMAT, "version": VERSION, "unit": unit, "records": rec.name,
         "in_row_bytes": int(s.shape[1]), "out_row_bytes": int(o.shape[1]),
         "frames": int(len(s)), "resident": {k: str(v) for k, v in resident.items()},
         **({"params": dict(params)} if params else {}),
         **({"calls": list(calls)} if calls else {}),
         **({"writer": writer} if writer else {})}
    mpath.write_text(json.dumps(m, indent=1) + "\n")
    read(mpath)
    return mpath
