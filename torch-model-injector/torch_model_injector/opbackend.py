"""Backends of the injector's unit-in-the-loop operator: the same operator computed by the
golden model, the unit's RTL in simulation, or the unit on the FPGA card.

The operator runtime (``agentsparse.runtime``; operator interface spec, section 2 and
addenda v0.2, v0.3) is the one API the injector drives for every backend but the
in-process golden one. ``RuntimeSession`` and ``CardTensorLike`` below state it as typing
protocols::

    sess = runtime.open(backend="golden"|"sim"|"fastsim"|"card", unit="module:function",
                        params={...}, **backend_options)    # one session per run
    t = sess.to(array, name=None, layout=None, channel=None)   # host -> card: a card tensor
    t.cpu() / t.numpy() / t.free(); t.shape, t.dtype, t.nbytes, t.layout, t.channel, ...
    e = sess.empty(shape, dtype, name=None, channel=None)
    y = sess.call(*operands, out=None, cfg={})  # operands: card tensors or host ndarrays,
                                                # checked against the unit's signature
    h = sess.load("weights/<target>", w_int)    # sugar: to(w, name, layout=<unit's>)
    y = sess.call(x, resident=h, cfg={})        # sugar: one stream + one resident operand
    sess.last_timing                            # host_s / transfer_s / kernel_s of that call
    sess.counters()                             # the last call's hardware counters (slow)
    sess.close()

``unit_model`` (a matrix-vector unit) uses the sugar: its quantized weights are one
resident operand per layer, (n_out, n_in) int8 C-contiguous, loaded once; each forward
call sends the quantized input vectors as int8 frames. ``Operator`` is the general form
for any operand signature (for example an attention-shaped unit with a query stream and
keys and values resident), with ``to_card`` / ``TorchCardTensor`` giving torch tensors a
``.to(card)`` / ``.cpu()`` spelling (a thin wrapper over ``sess.to``, no torch device).

Backends (``unit_model``'s ``backend``):

- ``golden`` (default): today's in-process path (``<function>_torch`` when present, else
  the NumPy golden function), no session; with ``backend_options.runtime`` set it goes
  through that runtime's ``golden`` backend instead.
- ``fake``: ``torch_model_injector.loopback``, a fake runtime with the same API and
  discipline that computes with the golden function (tests, dry runs; never evidence).
- ``sim``, ``fastsim``, ``card``: ``agentsparse.runtime`` (or ``backend_options.runtime``,
  a module with the runtime's ``open``). ``fastsim`` is the same kernel RTL as ``sim``
  under the compiled testbench (the same cycles and counters, 100 to 290 times faster;
  it needs Verilator, the hardware environment's ``bin`` on ``PATH``). ``card`` needs
  ``XILINX_XRT`` in the environment of the process (``source /opt/xilinx/xrt/setup.sh``
  in the shell that starts ``tmi``).

Sessions are pooled per (backend, unit, params, options) for the run: every targeted
layer of one run shares one session and loads its own resident weights; the last layer to
detach closes it.
"""

from __future__ import annotations

import importlib
import json
import os
import time
from typing import Any, Protocol

import numpy as np

BACKENDS = ("golden", "fake", "sim", "fastsim", "card")
#: backends that run the unit's RTL or the unit itself through the operator runtime
HARDWARE_BACKENDS = ("sim", "fastsim", "card")
DEFAULT_RUNTIME = "agentsparse.runtime"
LOOPBACK = "torch_model_injector.loopback"
#: the evidence tier of a backend's function record, unless its session states one
TIERS = {"golden": "model", "sim": "sim_rtl", "fastsim": "sim_rtl", "card": "fpga"}
#: backends that simulate the unit and say which frames they simulated
SIMULATED = ("sim", "fastsim")
XRT_HINT = (
    "the card backend drives XRT in this process and needs XILINX_XRT set: start the tmi "
    "process from a shell that ran `source /opt/xilinx/xrt/setup.sh`"
)
TIMING_KEYS = ("host_s", "transfer_s", "kernel_s")


#: ``backend_options`` keys the injector consumes (never passed to ``runtime.open``):
#: ``runtime`` (module), ``unit`` (the runtime's unit name), ``params`` (runtime-only unit
#: parameters, e.g. ``DENSE``), ``record_note`` (text appended to the function record's
#: note, e.g. the bitstream and its clock)
INJECTOR_OPTIONS = ("runtime", "unit", "params", "record_note")
#: counter keys that are not additive (a checksum, a status word)
NOT_SUMMED = ("checksum", "status", "result")
#: counter names ending so are a call's peak (``res_occ_max``): over calls and targets
#: they are maximised, never summed
PEAK_SUFFIXES = ("_max",)


def _is_peak(key: str) -> bool:
    return key.rsplit(".", 1)[-1].endswith(PEAK_SUFFIXES)


def merge_counters(into: dict[str, int | float], c: dict[str, int | float]) -> None:
    """Add counters ``c`` to ``into``: sums, except peaks (``*_max``), which are maximised."""
    for k, v in c.items():
        if _is_peak(k):
            into[k] = max(into.get(k, v), v)
        else:
            into[k] = into.get(k, 0) + v
#: mismatches a run summary keeps (in target order; every one is counted)
MISMATCH_LOG_RUN = 32


def _flat_counters(c: dict[str, Any], prefix: str = "") -> dict[str, int | float]:
    """Numeric counters, nested dicts flattened to ``outer.inner``; checksums and status
    words are skipped (their sum means nothing)."""
    out: dict[str, int | float] = {}
    for k, v in c.items():
        if k in NOT_SUMMED:
            continue
        if isinstance(v, dict):
            out.update(_flat_counters(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
    return out


class BackendError(RuntimeError):
    """A backend failed loudly: no partial result is ever used."""


class CardTensorLike(Protocol):
    """What ``sess.to`` / ``sess.empty`` / ``sess.call(out="card")`` return."""

    shape: tuple[int, ...]
    dtype: Any
    nbytes: int
    layout: str | None
    channel: int | None
    name: str | None

    def cpu(self) -> np.ndarray: ...

    def free(self) -> None: ...


class RuntimeSession(Protocol):
    """One session of the operator runtime (``runtime.open(...)``)."""

    last_timing: dict[str, float]

    def to(self, array: np.ndarray, name: str | None = None, layout: str | None = None,
           channel: int | None = None) -> CardTensorLike: ...

    def empty(self, shape: Any, dtype: Any, name: str | None = None,
              channel: int | None = None) -> CardTensorLike: ...

    def load(self, name: str, array: np.ndarray) -> CardTensorLike: ...

    def call(self, *operands: Any, out: Any = None, cfg: dict[str, Any] | None = None,
             resident: Any = None) -> Any: ...

    def counters(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def runtime_name(backend: str, options: dict[str, Any]) -> str | None:
    """The runtime module a backend goes through, or None for the in-process golden path."""
    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r}: one of {BACKENDS}")
    rt = options.get("runtime")
    if rt is not None:
        if not isinstance(rt, str) or not rt:
            raise ValueError("backend_options.runtime must be a module name")
        return rt
    if backend == "fake":
        return LOOPBACK
    if backend in HARDWARE_BACKENDS:
        return DEFAULT_RUNTIME
    return None


def _runtime_module(backend: str, options: dict[str, Any]) -> Any:
    rt_name = runtime_name(backend, options)
    assert rt_name is not None
    try:
        runtime = importlib.import_module(rt_name)
    except ImportError as e:
        raise BackendError(
            f"backend {backend!r} goes through the operator runtime {rt_name!r}, which this "
            f"interpreter cannot import ({e}); put the agentsparse checkout that has it on "
            "PYTHONPATH, or use backend 'golden' or 'fake'"
        ) from None
    if not callable(getattr(runtime, "open", None)):
        raise BackendError(f"{rt_name} has no open(): not an operator runtime")
    return runtime


def runtime_params(
    backend: str,
    unit: str,
    params: dict[str, Any],
    options: dict[str, Any],
    shape: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(params for runtime.open, params dropped)``.

    ``params`` are the injector golden model's parameters. A runtime with ``unit_info(unit)``
    states which parameters the unit takes (its signature's ``params``, else every name in
    ``params``); only those are passed, the others (for example the injector model's lanes
    and accumulator width) are dropped and reported. ``N_IN`` / ``N_OUT`` are filled from
    the layer's ``(n_out, n_in)`` shape when the unit takes them, and
    ``backend_options.params`` (runtime-only parameters such as ``DENSE``) are applied last.
    Without ``unit_info`` everything is passed unchanged."""
    runtime = _runtime_module(backend, options)
    extra = options.get("params") or {}
    if not isinstance(extra, dict):
        raise BackendError("backend_options.params must be an object")
    info_fn = getattr(runtime, "unit_info", None)
    if not callable(info_fn):
        return {**params, **extra}, {}
    try:
        info = info_fn(unit)
    except Exception as e:
        raise BackendError(f"{runtime.__name__}.unit_info({unit!r}) failed: {e} (set "
                           "backend_options.unit to the runtime's unit name)") from e
    accepted = list((info.get("signature") or {}).get("params") or info.get("params") or [])
    kept = {k: v for k, v in params.items() if k in accepted}
    dropped = {k: v for k, v in params.items() if k not in accepted}
    if shape is not None:
        for name, value in (("N_OUT", shape[0]), ("N_IN", shape[1])):
            if name in accepted and name not in kept:
                kept[name] = int(value)
    bad = sorted(set(extra) - set(accepted))
    if bad:
        raise BackendError(f"backend_options.params {bad}: unit {unit} takes {accepted}")
    return {**kept, **extra}, dropped


def _open(backend: str, unit: str, params: dict[str, Any], options: dict[str, Any]) -> Any:
    rt_name = runtime_name(backend, options)
    opts = {k: v for k, v in options.items() if k not in INJECTOR_OPTIONS}
    real = rt_name != LOOPBACK
    if backend == "card" and real and not os.environ.get("XILINX_XRT"):
        raise BackendError(f"backend 'card': XILINX_XRT is not set; {XRT_HINT}")
    runtime = _runtime_module(backend, options)
    as_backend = "golden" if backend == "fake" else backend
    try:
        return runtime.open(backend=as_backend, unit=unit, params=dict(params), **opts)
    except Exception as e:
        hint = f"; {XRT_HINT}" if backend == "card" else ""
        raise BackendError(
            f"{rt_name}.open(backend={as_backend!r}, unit={unit!r}) failed: {e}{hint}"
        ) from e


class _Pool:
    """Sessions shared by the layers of a run, keyed by (backend, unit, params, options)."""

    def __init__(self) -> None:
        self.sessions: dict[str, list[Any]] = {}  # key -> [session, users, opened_s]

    @staticmethod
    def key(backend: str, unit: str, params: dict[str, Any], options: dict[str, Any]) -> str:
        return json.dumps([backend, unit, params, options], sort_keys=True, default=str)

    def acquire(
        self, backend: str, unit: str, params: dict[str, Any], options: dict[str, Any]
    ) -> tuple[str, Any, float]:
        k = self.key(backend, unit, params, options)
        if k not in self.sessions:
            t = time.perf_counter()
            sess = _open(backend, unit, params, options)
            self.sessions[k] = [sess, 0, time.perf_counter() - t]
        entry = self.sessions[k]
        entry[1] += 1
        return k, entry[0], entry[2]

    def release(self, k: str) -> None:
        entry = self.sessions.get(k)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            del self.sessions[k]
            entry[0].close()


POOL = _Pool()


def _int_dtype(qmax: int) -> np.dtype:
    return np.dtype(np.int8) if qmax <= 127 else np.dtype(np.int16)


class BackendLink:
    """One target's connection to a runtime session: its resident weights, its calls, its
    accounting. Built by ``unit.UnitRunner`` when ``backend`` is not the in-process golden."""

    def __init__(
        self,
        *,
        backend: str,
        unit: str,
        params: dict[str, Any],
        options: dict[str, Any],
        layer: str,
        w_int: np.ndarray,
        x_qmax: int,
        w_qmax: int,
        cfg: dict[str, Any],
        counters_every: int,
    ) -> None:
        self.backend = backend
        self.runtime = runtime_name(backend, options)
        self.unit = options.get("unit", unit)
        self.layer = layer
        self.cfg = dict(cfg)
        self.record_note = str(options.get("record_note") or "")
        self.counters_every = counters_every
        self.xdtype = _int_dtype(x_qmax)
        self.n_out, self.n_in = int(w_int.shape[0]), int(w_int.shape[1])
        if backend == "card" and self.runtime != LOOPBACK and not os.environ.get("XILINX_XRT"):
            raise BackendError(f"backend 'card': XILINX_XRT is not set; {XRT_HINT}")
        self.runtime_params, self.dropped_params = runtime_params(
            backend, self.unit, params, options, (int(w_int.shape[0]), int(w_int.shape[1]))
        )
        self._key, self.session, self.open_s = POOL.acquire(
            backend, self.unit, self.runtime_params, options
        )
        self.closed = False
        w = np.ascontiguousarray(w_int.astype(_int_dtype(w_qmax), copy=False))
        t = time.perf_counter()
        try:
            self.handle = self.session.load(f"weights/{layer}", w)
        except Exception as e:
            self.close()
            raise BackendError(f"{self._where()}: loading the resident weights failed: {e}") from e
        self.load_s = time.perf_counter() - t
        self.resident_bytes = int(w.nbytes)
        self.calls = 0
        self.frames = 0
        #: rows the model computed through this target (``frames`` of them went to the
        #: backend; with ``sample_frames`` the others are the in-process golden model's)
        self.rows = 0
        #: on ``sim``/``fastsim``: frames the runtime simulated (its ``frames_simulated``;
        #: with its own ``sample_frames`` the others are its golden model's bytes), and the
        #: current forward call's mask of them over the frames sent (``call_mask``)
        self.frames_simulated: int | None = 0 if backend in SIMULATED else None
        self.call_mask: list[bool] = []
        self.frames_checked = 0
        self.mismatches = 0  # frames with at least one mismatching word
        self.words_checked = 0
        self.words_mismatched = 0
        #: the first mismatches (layer, forward and backend call, frame, row, output, values)
        self.first_mismatches: list[dict[str, Any]] = []
        #: set by the unit runner: ``sample`` or ``full``, and the seed of sampled positions
        self.check_mode = "sample"
        self.check_seed: int | None = None
        self.check_seed_given = False
        self.backend_s = 0.0
        self.host_prep_s = 0.0
        self.check_s = 0.0
        self.counters_s = 0.0
        self.timing: dict[str, float] = {}
        self.counter_sums: dict[str, int | float] = {}
        self.counter_samples = 0

    def _where(self, forward: int | None = None, call: int | None = None) -> str:
        w = f"unit_model on {self.layer} ({self.backend} backend, unit {self.unit})"
        if forward is not None:
            w += f", forward call {forward}"
        if call is not None:
            w += f", backend call {call}"
        return w

    @property
    def tier(self) -> str:
        return str(getattr(self.session, "tier", None) or TIERS.get(self.backend, "model"))

    @property
    def fake(self) -> bool:
        return bool(getattr(self.session, "fake", False))

    def call(self, x: np.ndarray, forward: int, j: int) -> np.ndarray:
        """One ``sess.call`` of ``x`` (frames, n_in); returns int64 (frames, n_out) or raises."""
        where = self._where(forward, j)
        t = time.perf_counter()
        try:
            y = self.session.call(x, resident=self.handle, cfg=self.cfg)
        except Exception as e:
            raise BackendError(f"{where}: the backend call failed: {e!r}") from e
        self.backend_s += time.perf_counter() - t
        self.calls += 1
        self.frames += int(x.shape[0])
        for k, v in (getattr(self.session, "last_timing", None) or {}).items():
            if k in TIMING_KEYS and isinstance(v, (int, float)):
                self.timing[k] = self.timing.get(k, 0.0) + float(v)
        if not isinstance(y, np.ndarray) or not np.issubdtype(y.dtype, np.integer):
            what = type(y).__name__ + (f" of {y.dtype}" if isinstance(y, np.ndarray) else "")
            raise BackendError(f"{where}: the backend returned {what}, not an integer ndarray")
        if y.shape != (x.shape[0], self.n_out):
            raise BackendError(
                f"{where}: the backend returned shape {tuple(y.shape)} for {x.shape[0]} frames, "
                f"expected {(x.shape[0], self.n_out)}; no partial result is used"
            )
        if self.frames_simulated is not None:  # what the simulation actually ran
            sim = (self.session.counters() or {}).get("frames_simulated")
            if sim is None:
                raise BackendError(f"{where}: the {self.backend} runtime did not say which "
                                   "frames it simulated (no frames_simulated in its counters)")
            done = set(int(i) for i in sim)
            self.frames_simulated += len(done)
            self.call_mask.extend(i in done for i in range(int(x.shape[0])))
        if self.counters_every and self.calls % self.counters_every == 0:
            t = time.perf_counter()
            merge_counters(self.counter_sums, _flat_counters(self.session.counters() or {}))
            self.counter_samples += 1
            self.counters_s += time.perf_counter() - t
        return y.astype(np.int64, copy=False)

    def describe(self) -> dict[str, Any]:
        def r6(v: float) -> float:
            return round(v, 6)

        return {
            "backend": self.backend,
            "runtime": self.runtime,
            "unit": self.unit,
            "tier": self.tier,
            "fake": self.fake,
            "cfg": self.cfg,
            "record_note": self.record_note,
            "runtime_params": self.runtime_params,
            "dropped_params": self.dropped_params,
            "backend_calls": self.calls,
            "frames_sent": self.frames,
            **({"frames_simulated": self.frames_simulated}
               if self.frames_simulated is not None else {}),
            "rows_total": self.rows,
            "frames_checked": self.frames_checked,
            "mismatches": self.mismatches,
            "words_checked": self.words_checked,
            "words_mismatched": self.words_mismatched,
            "check": self.check_mode,
            "check_seed": self.check_seed,
            "check_seed_given": self.check_seed_given,
            "first_mismatches": list(self.first_mismatches),
            "resident_bytes": self.resident_bytes,
            "wall_s": {
                "session_open": r6(self.open_s),
                "weights_load": r6(self.load_s),
                "host_prep": r6(self.host_prep_s),
                "backend_call": r6(self.backend_s),
                "check": r6(self.check_s),
                "counters": r6(self.counters_s),
                **{f"backend_{k[:-2]}": r6(v) for k, v in sorted(self.timing.items())},
            },
            "counters": {"samples": self.counter_samples, "every": self.counters_every,
                         "sums": self.counter_sums},
        }

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            POOL.release(self._key)


class TorchCardTensor:
    """A card tensor seen from torch: ``.cpu()`` returns a torch tensor (exact round trip),
    ``.handle`` is the runtime's card tensor (an operand of ``Operator`` calls)."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.handle.shape)

    def cpu(self) -> Any:
        import torch

        return torch.from_numpy(np.asarray(self.handle.cpu()))

    def free(self) -> None:
        self.handle.free()


def to_card(
    tensor: Any, sess: Any, *, name: str | None = None, layout: str | None = None,
    channel: int | None = None,
) -> TorchCardTensor:
    """``tensor.to(card)`` spelled for a torch tensor (or ndarray): ``sess.to`` of its
    contiguous CPU copy. Integer tensors keep their dtype; nothing else is converted."""
    a = tensor.detach().cpu().contiguous().numpy() if hasattr(tensor, "detach") else tensor
    return TorchCardTensor(sess.to(np.ascontiguousarray(a), name=name, layout=layout,
                                   channel=channel))


class Operator:
    """A unit with any operand signature, called from torch through a runtime session.

    ``op = Operator("fake", "torch_model_injector.loopback:attend", {"SHIFT": 4})``;
    ``k = op.to(keys, name="keys", layout="row")``; ``y = op(q, k, v)`` returns a torch
    tensor (``out="card"`` keeps it on the card as a ``TorchCardTensor``, which can be the
    stream operand of the next call). Operands are torch tensors, ndarrays or card
    tensors; torch tensors are sent as their CPU arrays. Results are validated (integer
    ndarray) and errors carry the operator's name, never a partial result."""

    def __init__(
        self,
        backend: str,
        unit: str,
        params: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.backend = backend
        self.unit = unit
        self.options = dict(options or {})
        if runtime_name(backend, self.options) is None:
            raise ValueError("Operator runs through a runtime session: backend fake, sim, "
                             "fastsim or card, or golden with backend_options.runtime")
        self._key, self.session, self.open_s = POOL.acquire(
            backend, unit, dict(params or {}), self.options
        )
        self.calls = 0
        self.closed = False

    def to(self, tensor: Any, **kw: Any) -> TorchCardTensor:
        return to_card(tensor, self.session, **kw)

    def empty(self, shape: Any, dtype: Any, **kw: Any) -> TorchCardTensor:
        return TorchCardTensor(self.session.empty(shape, dtype, **kw))

    def __call__(self, *operands: Any, out: Any = None,
                 cfg: dict[str, Any] | None = None,
                 params: dict[str, Any] | None = None) -> Any:
        import torch

        ops = []
        for o in operands:
            if isinstance(o, TorchCardTensor):
                ops.append(o.handle)
            elif isinstance(o, torch.Tensor):
                ops.append(np.ascontiguousarray(o.detach().cpu().numpy()))
            else:
                ops.append(o)
        dst = out.handle if isinstance(out, TorchCardTensor) else out
        where = f"operator {self.unit} ({self.backend} backend), call {self.calls}"
        try:
            kw = {"params": params} if params else {}
            y = self.session.call(*ops, out=dst, cfg=cfg or {}, **kw)
        except Exception as e:
            raise BackendError(f"{where}: {e!r}") from e
        self.calls += 1
        if dst is not None:
            return out if isinstance(out, TorchCardTensor) else TorchCardTensor(y)
        if not isinstance(y, np.ndarray) or not np.issubdtype(y.dtype, np.integer):
            raise BackendError(f"{where}: the backend returned {type(y).__name__}, not an "
                               "integer ndarray")
        return torch.from_numpy(y)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            POOL.release(self._key)

    def __enter__(self) -> Operator:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def summarize_links(per_target: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Run totals of every target's ``unit.backend`` block (``FixedPointLinear.describe``),
    or None when no target ran through a session. When the targets ran on different
    backends, runtimes, units or tiers, ``backend`` and ``tier`` are ``"mixed"`` (``mixed``
    names what differs; ``per_target`` says where each ran), never the first target's;
    ``fake`` is true when any target ran on a fake."""
    links = {
        name: d["unit"]["backend"]
        for name, d in per_target.items()
        if isinstance(d.get("unit"), dict) and d["unit"].get("backend")
    }
    if not links:
        return None
    first = next(iter(links.values()))
    totals: dict[str, Any] = {
        k: sum(int(b.get(k) or 0) for b in links.values())
        for k in ("backend_calls", "frames_sent", "frames_checked", "mismatches",
                  "words_checked", "words_mismatched", "resident_bytes")
    }
    if all("rows_total" in b for b in links.values()):  # older blocks have no row count
        totals["rows_total"] = sum(int(b["rows_total"]) for b in links.values())
    if all("frames_simulated" in b for b in links.values()):  # a simulation's own count
        totals["frames_simulated"] = sum(int(b["frames_simulated"]) for b in links.values())
    through = totals.get("frames_simulated", totals["frames_sent"])  # through the unit
    wall: dict[str, float] = {}
    for b in links.values():
        for k, v in b["wall_s"].items():
            if k != "session_open":
                wall[k] = wall.get(k, 0.0) + v
    wall["session_open"] = max(b["wall_s"]["session_open"] for b in links.values())
    totals["wall_s"] = {k: round(v, 6) for k, v in sorted(wall.items())}
    # hardware counters over every target (res_active_cycles included when the shell has
    # it): sums of the sampled calls, peaks maximised; ``samples`` of ``calls`` were read
    sums: dict[str, int | float] = {}
    samples = 0
    for b in links.values():
        cnt = b.get("counters") or {}
        merge_counters(sums, cnt.get("sums") or {})
        samples += int(cnt.get("samples") or 0)
    totals["counters"] = {"samples": samples, "calls": totals["backend_calls"],
                          "every_call": samples == totals["backend_calls"] > 0,
                          "sums": dict(sorted(sums.items()))}
    seeds = sorted({b.get("check_seed") for b in links.values()} - {None})
    first_mm = [e for b in links.values() for e in b.get("first_mismatches") or []]
    check = {
        "mode": first.get("check", "sample"),
        # every frame the backend returned was compared word for word, and every row the
        # model computed went to the backend (``sample_frames`` sends a sample)
        "every_frame": totals["frames_checked"] == through == totals["frames_sent"] > 0
        and totals.get("rows_total", totals["frames_sent"]) == totals["frames_sent"],
        "seed": seeds[0] if len(seeds) == 1 else seeds or None,
        "seed_given": bool(first.get("check_seed_given")),
        "first_mismatches": first_mm[:MISMATCH_LOG_RUN],
    }
    # where the run's units ran: one place, or "mixed" (each target's block says which);
    # a function record names one backend and tier, so a mixed run gets none
    where = {k: {json.dumps(b.get(k), sort_keys=True, default=str) for b in links.values()}
             for k in ("backend", "runtime", "unit", "tier", "fake")}
    mixed = sorted(k for k, v in where.items() if len(v) > 1)
    return {
        "backend": "mixed" if mixed else first["backend"],
        "runtime": "mixed" if "runtime" in mixed else first["runtime"],
        "unit": "mixed" if "unit" in mixed else first["unit"],
        "tier": "mixed" if mixed else first["tier"],
        "fake": any(bool(b.get("fake")) for b in links.values()),
        **({"mixed": mixed} if mixed else {}),
        "runtime_params": first.get("runtime_params"),
        "dropped_params": first.get("dropped_params"),
        "record_note": first.get("record_note", ""),
        "targets": len(links),
        "check": check,
        "totals": totals,
        "per_target": links,
    }


__all__ = [
    "BACKENDS",
    "HARDWARE_BACKENDS",
    "CardTensorLike",
    "Operator",
    "RuntimeSession",
    "TorchCardTensor",
    "to_card",
    "BackendError",
    "BackendLink",
    "POOL",
    "XRT_HINT",
    "runtime_name",
    "summarize_links",
]
