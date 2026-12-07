"""Operator-frame captures: a sequence of operator frames, the input of an operator unit
taken from a real model run (or written from synthetic data), with what each frame reads
and what it must return (format ``operator-frames`` 1.0, ``docs/operator-frames.md``).

A capture is a pair, as a tensor capture is (``bridge.md``): ``<stem>.frames.json`` (the
manifest, plain JSON) and ``<stem>.npz`` (the arrays). The manifest names the unit and its
operand signature, the parameters the frames were made for, the **groups** (consecutive
frames that share one set of resident operands: one call of the unit, listed under
``calls``), and per **frame** its identity (model, layer, head, step, the model call) and
whatever else the writer keeps as JSON. Version 1.1 keeps the parameters apart:
``params`` are the unit's build parameters the frames were made for (compared with the
unit's), ``frame_params`` describe the frames' data (fields every frame's descriptor
carries, such as a stored representation; never compared with a unit parameter, so a
study parameter of the same name cannot collide with them, as one once did), and a
group's ``params`` are its per-call parameters. A 1.0 capture reads as before (its
``params`` taken as written, no ``frame_params``). The arrays are the stream operand's rows
(``stream``), the expected output rows (``expected``), the resident operands
(``resident.<operand>.<k>``, each stored once however many groups share it), the frames'
read traces (``reads.*``, indexed by frame) and per-frame numbers (``frame.<key>``: host
floats such as ``sigma``, counts such as ``requests``).

    from agentsparse.bridge import opframes
    opframes.write("captures/l3h1", unit="fdot", signature=SIGNATURE, params={"DENSE": 0},
                   calls=[{"stream": x, "resident": {"k": k}, "expected": y,
                           "frames": [{"layer": 3, "head": 1, "step": s, "call": 0,
                                       "reads": [{"operand": "k", "offset": o, "bytes": n,
                                                  "purpose": "key"}], "sigma": 0.02}]}],
                   provenance={"writer": "model/make_capture.py", "source": "tiny attention"})
    cap = opframes.read("captures/l3h1")        # validated; arrays loaded lazily
    for call in cap.calls():                    # FrameCall: operands, expected, frames
        y = golden(*call.operands, **call.params)
    cap.reads(7)                                # frame 7's trace: operand, offset, bytes, purpose
    bad = opframes.check(cap, golden_fn)         # frames whose golden output differs

This module needs NumPy only (no injector, no torch): it is the reference writer, and the
reader the harness testbenches and fastsim use (``asp harness sim``, ``asp regress``
through ``harness``, a points entry ``{"capture": "<stem>"}``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BridgeError

FORMAT = "operator-frames"
VERSION = "1.1"  # 1.1: frame_params apart from the build params (1.0 captures still read)
MANIFEST_SUFFIX = ".frames.json"
# per-frame identity keys (any may be null): ``call`` is the model's call (a teacher-forced
# window, a decode step's forward), not the capture's group; steps repeat across calls
IDENTITY = ("model", "layer", "head", "step", "call")
REQUIRED = ("format", "version", "unit", "signature", "params", "calls", "frames",
            "provenance")
READ_FIELDS = ("operand", "offset", "bytes", "purpose")  # one read of a trace


def paths(stem: str | Path) -> tuple[Path, Path]:
    """``(manifest, arrays)`` of a capture given its stem, manifest or ``.npz``."""
    s = str(stem)
    for suffix in (MANIFEST_SUFFIX, ".npz"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return Path(s + MANIFEST_SUFFIX), Path(s + ".npz")


@dataclass
class FrameCall:
    """One group of a capture, run as one call of the unit: its operands in signature
    order (``None`` for an omitted optional operand), its parameters, its expected output
    rows and its frames (the manifest entries with their per-frame numbers merged in)."""

    index: int
    operands: list[np.ndarray | None]
    params: dict[str, Any]  # build parameters and this call's per-call ones
    expected: np.ndarray
    frames: list[dict[str, Any]]
    first: int  # index of its first frame in the capture
    read_bytes: int = 0  # bytes its frames' traces read
    frame_params: dict[str, Any] = field(default_factory=dict)  # the frames' data (1.1)

    @property
    def useful_bytes(self) -> int:
        """Bytes of resident data the frames read (their traces, summed)."""
        return self.read_bytes


@dataclass
class OperatorFrames:
    """A validated capture (:func:`read`)."""

    manifest: dict[str, Any]
    path: Path
    arrays: Any = field(repr=False)  # the open .npz

    @property
    def unit(self) -> str:
        return str(self.manifest["unit"])

    @property
    def n_frames(self) -> int:
        return len(self.manifest["frames"])

    @property
    def stem(self) -> str:
        return self.path.name[: -len(MANIFEST_SUFFIX)]

    @property
    def version(self) -> str:
        return str(self.manifest["version"])

    @property
    def build_params(self) -> dict[str, Any]:
        """The unit build parameters the frames were made for (``params``; in a 1.0
        capture whatever its writer put there)."""
        return dict(self.manifest["params"])

    @property
    def frame_params(self) -> dict[str, Any]:
        """What the frames' data is (``frame_params``, 1.1); ``{}`` for a 1.0 capture."""
        return dict(self.manifest.get("frame_params") or {})

    def operand_shapes(self, k: int) -> list[tuple[tuple[int, ...], np.dtype] | None]:
        """Call ``k``'s operands as ``(shape, dtype)`` in signature order (``None`` for an
        omitted one), read from the array headers alone: what a memory plan needs before
        the arrays are loaded (``runtime.Session.check_fit`` with ``ShapeOnly``)."""
        m = self.manifest
        c = m["calls"][k]
        lo, hi = c["frames"]
        out: list[tuple[tuple[int, ...], np.dtype] | None] = []
        for spec in m["signature"]["operands"]:
            if spec["role"] == "stream":
                shape, dt = self._header("stream")
                out.append(((hi - lo, *shape[1:]), dt))
            else:
                key = c["resident"].get(spec["name"])
                out.append(None if key is None else self._header(key))
        return out

    def _header(self, name: str) -> tuple[tuple[int, ...], np.dtype]:
        import zipfile

        npz = self.path.with_name(self.stem + ".npz")
        with zipfile.ZipFile(npz) as z, z.open(name + ".npy") as fh:
            major, _ = np.lib.format.read_magic(fh)
            read = (np.lib.format.read_array_header_1_0 if major == 1
                    else np.lib.format.read_array_header_2_0)
            shape, _, dtype = read(fh)
        return tuple(int(v) for v in shape), np.dtype(dtype)

    def reads(self, frame: int) -> dict[str, Any]:
        """Frame ``frame``'s read trace as arrays: ``operand`` and ``purpose`` (names),
        ``offset``, ``bytes`` (int64), in trace order (empty when the capture has none)."""
        m = self.manifest.get("reads")
        if not m:
            return {"operand": [], "purpose": [], "offset": np.zeros(0, np.int64),
                    "bytes": np.zeros(0, np.int64)}
        idx = self.arrays["reads.index"]
        lo, hi = int(idx[frame]), int(idx[frame + 1])
        ops, purp = m["operands"], m["purposes"]
        return {"operand": [ops[i] for i in self.arrays["reads.operand"][lo:hi]],
                "purpose": [purp[i] for i in self.arrays["reads.purpose"][lo:hi]],
                "offset": self.arrays["reads.offset"][lo:hi],
                "bytes": self.arrays["reads.bytes"][lo:hi]}

    def values(self, key: str) -> np.ndarray:
        """Per-frame numbers ``key`` (``frame.<key>``), one per frame."""
        return np.asarray(self.arrays[f"frame.{key}"])

    def call(self, k: int) -> FrameCall:
        m = self.manifest
        c = m["calls"][k]
        lo, hi = c["frames"]
        ops: list[np.ndarray | None] = []
        for spec in m["signature"]["operands"]:
            if spec["role"] == "stream":
                ops.append(np.asarray(self.arrays["stream"][lo:hi]))
            else:
                key = c["resident"].get(spec["name"])
                ops.append(None if key is None else np.asarray(self.arrays[key]))
        frames = [dict(f) for f in m["frames"][lo:hi]]
        for key in m.get("frame_values", []):
            vals = self.arrays[f"frame.{key}"][lo:hi]
            for f, v in zip(frames, vals, strict=True):
                f[key] = v.item()
        nbytes = 0
        if m.get("reads"):
            idx = self.arrays["reads.index"]
            nbytes = int(self.arrays["reads.bytes"][int(idx[lo]):int(idx[hi])].sum())
        return FrameCall(k, ops, {**m["params"], **c.get("params", {})},
                         np.asarray(self.arrays["expected"][lo:hi]), frames, lo, nbytes,
                         frame_params=dict(m.get("frame_params") or {}))

    def calls(self) -> list[FrameCall]:
        return [self.call(k) for k in range(len(self.manifest["calls"]))]


def _shape_ok(spec: dict[str, Any], shape: tuple[int, ...]) -> bool:
    want = spec["shape"]
    return len(want) == len(shape) and all(
        not isinstance(w, int) or w == s for w, s in zip(want, shape, strict=True))


def _dtype_ok(dtype: Any, allowed: Any) -> bool:
    return str(dtype) in str(allowed).split("|")


def validate(manifest: dict[str, Any], arrays: Any) -> list[str]:
    """Problems of a capture against format 1.0 (empty: valid)."""
    out = [f"manifest lacks {k!r}" for k in REQUIRED if k not in manifest]
    if out:
        return out
    if manifest["format"] != FORMAT:
        return [f"format {manifest['format']!r}, expected {FORMAT!r}"]
    if str(manifest["version"]).split(".")[0] != VERSION.split(".")[0]:
        return [f"version {manifest['version']}: this reader reads {VERSION}"]
    fp = manifest.get("frame_params")
    if fp is not None:
        if not isinstance(fp, dict):
            return ["frame_params: an object"]
        both = sorted(set(fp) & set(manifest["params"]))
        if both:
            return [f"frame_params and params both name {both}"]
    sig = manifest["signature"]
    names = set(getattr(arrays, "files", arrays))
    streams = [s for s in sig.get("operands", []) if s.get("role") == "stream"]
    if len(streams) != 1:
        out.append("the signature needs exactly one stream operand")
    n = len(manifest["frames"])
    for key in ("stream", "expected"):
        if key not in names:
            out.append(f"no array {key!r}")
        elif arrays[key].shape[:1] != (n,):
            out.append(f"{key}: {arrays[key].shape[0]} rows for {n} frames")
    if out:
        return out
    if streams and not _shape_ok({**streams[0], "shape": streams[0]["shape"][1:]},
                                 arrays["stream"].shape[1:]):
        out.append(f"stream rows {arrays['stream'].shape[1:]} do not match "
                   f"{streams[0]['shape']}")
    if streams and not _dtype_ok(arrays["stream"].dtype, streams[0]["dtype"]):
        out.append(f"stream dtype {arrays['stream'].dtype}, signature {streams[0]['dtype']}")
    if not _dtype_ok(arrays["expected"].dtype, sig["out"]["dtype"]):
        out.append(f"expected dtype {arrays['expected'].dtype}, signature "
                   f"{sig['out']['dtype']}")
    covered = 0
    for k, c in enumerate(manifest["calls"]):
        lo, hi = c.get("frames", (None, None))
        if lo != covered or not isinstance(hi, int) or hi < lo:
            out.append(f"call {k}: frames {c.get('frames')} do not continue at {covered}")
            break
        covered = hi
        for spec in sig["operands"]:
            if spec["role"] != "resident":
                continue
            key = c.get("resident", {}).get(spec["name"])
            if key is None:
                if not spec.get("optional"):
                    out.append(f"call {k}: no resident operand {spec['name']!r}")
            elif key not in names:
                out.append(f"call {k}: array {key!r} missing")
            elif not _dtype_ok(arrays[key].dtype, spec["dtype"]):
                out.append(f"call {k}: {key} dtype {arrays[key].dtype}, signature "
                           f"{spec['dtype']}")
    if covered != n:
        out.append(f"the calls cover {covered} of {n} frames")
    rm = manifest.get("reads")
    if rm:
        res_names = {s["name"] for s in sig["operands"] if s["role"] == "resident"}
        need = [f"reads.{f}" for f in ("index", *READ_FIELDS)]
        missing = [a for a in need if a not in names]
        if missing:
            out.append(f"reads: arrays {missing} missing")
        else:
            idx = np.asarray(arrays["reads.index"])
            total = len(arrays["reads.offset"])
            if (idx.shape != (n + 1,) or idx[0] != 0 or idx[-1] != total
                    or np.any(np.diff(idx) < 0)):
                out.append("reads.index: not F+1 ascending offsets from 0 to the reads")
            if any(len(arrays[f"reads.{f}"]) != total for f in READ_FIELDS):
                out.append("reads: the field arrays differ in length")
            bad = sorted(set(rm.get("operands", [])) - res_names)
            if bad:
                out.append(f"reads name {bad}, not resident operands")
            if total and (np.min(arrays["reads.offset"]) < 0 or np.min(arrays["reads.bytes"]) < 0):
                out.append("reads: a negative offset or size")
    for key in manifest.get("frame_values", []):
        a = f"frame.{key}"
        if a not in names or arrays[a].shape != (n,):
            out.append(f"{a}: missing or not one value per frame")
    return out


def read(stem: str | Path) -> OperatorFrames:
    """The capture at ``stem`` (its stem, manifest or ``.npz``), validated; raises
    :class:`BridgeError` naming every problem."""
    mpath, apath = paths(stem)
    if not mpath.is_file() or not apath.is_file():
        raise BridgeError(f"no operator-frame capture at {mpath} + {apath.name}")
    try:
        manifest = json.loads(mpath.read_text())
    except json.JSONDecodeError as exc:
        raise BridgeError(f"{mpath}: not JSON ({exc})") from None
    arrays = np.load(apath, allow_pickle=False)
    problems = validate(manifest, arrays)
    if problems:
        raise BridgeError(f"{mpath}: " + "; ".join(problems))
    return OperatorFrames(manifest, mpath, arrays)


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    return v


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Number | np.number) and not isinstance(v, bool | np.bool_)


def write(stem: str | Path, *, unit: str, signature: dict[str, Any], params: dict[str, Any],
          calls: Sequence[dict[str, Any]], provenance: dict[str, Any],
          frame_params: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """Write a capture (the reference writer). ``params``: the unit build parameters the
    frames were made for; ``frame_params``: what the frames' data is, which no unit
    parameter is compared with (a stored representation, key levels; module doc).
    ``calls``: per group of frames ``stream``
    (one row per frame), ``resident`` (operand name -> array; an array equal to an earlier
    group's is stored once), ``expected`` (one row per frame), ``frames`` (one dict per
    frame: the identity keys, ``reads`` as ``[{"operand", "offset", "bytes", "purpose"?}]``,
    numbers such as ``sigma``, ``scale`` or ``requests``, anything else as JSON), and
    optionally ``params`` (per-call values). Reads go to ``reads.*`` arrays, numbers to
    ``frame.<key>`` arrays (a key must be a number in every frame or in none), the rest to
    the manifest. ``provenance`` is kept as given, with ``created`` added. Returns
    ``(manifest, arrays)``; the result is read back and validated."""
    if not calls:
        raise BridgeError("a capture holds at least one call")
    mpath, apath = paths(stem)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    stored: dict[tuple[str, str], str] = {}  # (operand, content digest) -> array name
    frames: list[dict[str, Any]] = []
    numbers_: dict[str, list[Any]] = {}
    ops_names: list[str] = []
    purposes: list[str] = []
    r_idx, r_op, r_off, r_n, r_pur = [0], [], [], [], []
    has_reads = False
    entries, streams, expected = [], [], []
    for k, c in enumerate(calls):
        x, y = np.asarray(c["stream"]), np.asarray(c["expected"])
        meta = list(c.get("frames") or [{} for _ in range(len(x))])
        if not len(x) == len(y) == len(meta):
            raise BridgeError(f"call {k}: {len(x)} stream rows, {len(y)} expected rows, "
                              f"{len(meta)} frame entries")
        lo = len(frames)
        for f in meta:
            reads = f.get("reads")
            if reads is not None:
                has_reads = True
                for r in reads:
                    for name, table, col in ((r["operand"], ops_names, r_op),
                                             (r.get("purpose", ""), purposes, r_pur)):
                        if name not in table:
                            table.append(name)
                        col.append(table.index(name))
                    r_off.append(int(r["offset"]))
                    r_n.append(int(r["bytes"]))
            r_idx.append(len(r_off))
            entry = {**{key: f.get(key) for key in IDENTITY}, "group": k,
                     "index": len(frames)}
            for key, v in f.items():
                if key in IDENTITY or key == "reads":
                    continue
                if _is_number(v):
                    numbers_.setdefault(key, [None] * len(frames))
                else:
                    entry[key] = v
            for key in numbers_:
                numbers_[key].append(f.get(key))
            frames.append(entry)
        res = {}
        for name, a in (c.get("resident") or {}).items():
            a = np.ascontiguousarray(a)
            digest = hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest()
            key = stored.get((name, digest + str(a.dtype) + str(a.shape)))
            if key is None:
                key = f"resident.{name}.{len(stored)}"
                arrays[key] = a
                stored[(name, digest + str(a.dtype) + str(a.shape))] = key
            res[name] = key
        entries.append({"frames": [lo, len(frames)], "resident": res,
                        **({"params": c["params"]} if c.get("params") else {})})
        streams.append(x)
        expected.append(y)
    for key, vals in numbers_.items():
        if any(v is None or not _is_number(v) for v in vals):
            raise BridgeError(f"frame key {key!r}: a number in some frames, not in all")
        arrays[f"frame.{key}"] = np.asarray(vals)
    arrays["stream"] = np.concatenate(streams)
    arrays["expected"] = np.concatenate(expected)
    manifest: dict[str, Any] = {  # 1.0 when nothing of 1.1 is used: readable by 1.0 readers
        "format": FORMAT, "version": VERSION if frame_params else "1.0", "unit": unit,
        "signature": _jsonable(json.loads(json.dumps(signature))),
        "params": _jsonable(dict(params)),
        **({"frame_params": _jsonable(dict(frame_params))} if frame_params else {}),
        "calls": entries, "frames": _jsonable(frames),
        "provenance": {**_jsonable(dict(provenance)),
                       "created": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")},
    }
    if numbers_:
        manifest["frame_values"] = sorted(numbers_)
    if has_reads:
        manifest["reads"] = {"operands": ops_names, "purposes": purposes}
        arrays["reads.index"] = np.asarray(r_idx, dtype=np.int64)
        arrays["reads.operand"] = np.asarray(r_op, dtype=np.int16)
        arrays["reads.purpose"] = np.asarray(r_pur, dtype=np.int16)
        arrays["reads.offset"] = np.asarray(r_off, dtype=np.int64)
        arrays["reads.bytes"] = np.asarray(r_n, dtype=np.int64)
    with open(apath, "wb") as fh:
        np.savez(fh, **arrays)
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    read(mpath)  # what was written must read back valid
    return mpath, apath


def check(cap: OperatorFrames, golden: Callable[..., Any]) -> list[dict[str, Any]]:
    """Run ``golden(*operands, **params)`` on every group and compare it frame by frame
    with the capture's expected rows (the golden output cast to the expected rows' dtype
    and shape must equal them); returns one entry per frame that differs (``{"frame",
    "call", "identity", "first_index", "golden", "expected"}``, ``call`` the group)."""
    bad = []
    for call in cap.calls():
        ops = list(call.operands)
        while ops and ops[-1] is None:
            ops.pop()
        y = golden(*ops, **call.params)
        y = np.asarray(y["out"] if isinstance(y, dict) else y)
        if y.shape != call.expected.shape:
            raise BridgeError(f"call {call.index}: golden output {y.shape}, capture "
                              f"{call.expected.shape}")
        for i in range(len(y)):
            if not np.array_equal(y[i], call.expected[i]):
                j = int(np.flatnonzero(y[i].reshape(-1) != call.expected[i].reshape(-1))[0])
                f = call.frames[i]
                bad.append({"frame": call.first + i, "call": call.index,
                            "identity": {k: f.get(k) for k in IDENTITY}, "first_index": j,
                            "golden": y[i].reshape(-1)[j].item(),
                            "expected": call.expected[i].reshape(-1)[j].item()})
    return bad


def summary(cap: OperatorFrames) -> dict[str, Any]:
    """What ``asp bridge frames info`` prints."""
    m = cap.manifest
    ids = {k: sorted({f.get(k) for f in m["frames"] if f.get(k) is not None}, key=str)
           for k in IDENTITY}
    nreads = int(len(cap.arrays["reads.offset"])) if m.get("reads") else 0
    return {"capture": str(cap.path), "format": f"{m['format']} {m['version']}",
            "unit": m["unit"], "frames": cap.n_frames, "calls": len(m["calls"]),
            "resident_arrays": len({v for c in m["calls"] for v in c["resident"].values()}),
            "params": m["params"], "frame_params": m.get("frame_params", {}),
            "identity": {k: v[:8] for k, v in ids.items() if v},
            "reads": nreads,
            "reads_bytes": int(cap.arrays["reads.bytes"].sum()) if nreads else 0,
            "frame_values": m.get("frame_values", []), "provenance": m["provenance"]}
