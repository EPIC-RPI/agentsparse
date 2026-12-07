"""The runtime session: card tensors, operand checking and the call path shared by the
backends (``golden``, ``sim``, ``fastsim``, ``card``).

A backend provides storage (:meth:`Backend.alloc` returns a :class:`Buffer`: an address
on a memory channel and a host view of its bytes) and one operation, :meth:`Backend.run`:
execute a call whose operands and output are buffers. Everything else (layouts, the
operand signature, pooled staging of host arrays, idempotent ``load``, timing keys) is
here, so the backends differ only in what runs the call.

Memory: a card tensor's buffer goes back to its backend when the tensor is freed
(``t.free()``), when the last reference to it is dropped, or when its session closes;
backends on host memory (``golden``, ``sim``, ``fastsim``: an ``arena``) then reuse the
range. :meth:`Session.check_fit` (and :meth:`Session.call_many`, before its first call)
refuses a set of calls whose staged operands and outputs cannot fit before anything runs.

Per-call parameters: ``sess.call(..., params={"DENSE": 1})`` sets parameters the unit
carries at run time (``OperatorUnit.per_call``: ``K`` and ``DENSE`` of ``topk_matvec``, a
study's ``PER_CALL``) for that call only; every other parameter is the session's (the
bitstream's on the card).

Engine arrays (``harness/operator/engines.py``: N copies of the unit, engine k on its own
master and pseudo-channel ``HBM[pcs[k]]``, frame f to engine f mod N, outputs in input
order): when the backend's unit is one (``engines=`` on ``sim``/``fastsim``, the
bitstream's ``build.json`` on the card), ``sess.engines`` is ``{"n", "pcs"}``. A resident
operand is then one image for every engine (a host array, or ``sess.replicate(array)``:
a copy on each engine's channel) or one per engine (a list of N host arrays or card
tensors, ``sess.to(a, channel=sess.engines["pcs"][k])``, or ``sess.per_engine([...])``);
the call writes every engine's operand table and the golden model runs engine k's
frames against engine k's operands (``engines.per_engine_golden``).

A unit that writes its resident memory (the slot's write port, or a descriptor's
``golden_resident``; :func:`unit_writes`): after a call, its resident operands hold what
it wrote on every backend, as card memory does, so the next call (of this session or of
another session on the same memory) reads the written image. ``sim`` and ``fastsim`` copy
the simulated kernel's memory of every resident operand back after the call, ``golden``
writes the unit's ``golden_resident`` image (a writing unit without one writes nothing
there), the card's memory holds it already. Such a unit's calls run one by one in
:meth:`Session.call_many` (no fastsim batch: a batch prepares the next call before the
last one ran).

Refused alike on every backend (this layer, one message each): a channel that is not a
memory channel (:func:`check_channel`), a ``timeout_s`` that is not a positive number of
seconds (:func:`call_timeout`), an operand or ``out=`` tensor of a session on other memory,
a ``soft_reset()`` on a kernel built without soft reset (:func:`no_soft_reset`; ``golden``
runs no kernel and has nothing to reset). Every backend programs the same output region
for a call: the call's output bytes exactly (:meth:`CallPlan.out_region_bytes`).

Timing (``Session.last_timing``): ``host_s`` (host work), ``transfer_s`` (card: staging
and syncs) and ``kernel_s``, the span from the START the shell takes to the end of the
call (busy low). The card measures it with the host's wall clock (from the START write to
the STATUS read that showed the call done: one register write's latency and the polling
grain included); ``sim`` and ``fastsim`` give it in simulated time (the call's busy cycles
at the slot's nominal ``CLK_MHZ``, not a bitstream's achieved clock). ``counters()``
says which (``"kernel_s_simulated"``).
"""

from __future__ import annotations

import inspect
import itertools
import time
import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentsparse.harness.operator import units as op_units

from . import layout as lay

RUNTIME_CFG_KEYS = frozenset({"timeout_s"})  # per-call options every backend accepts


class RuntimeCallError(RuntimeError):
    """A call that failed loudly: wrong operands, a kernel that did not finish, a result
    of the wrong length, or a mismatch against the golden model."""


def check_channel(channel: Any) -> int:
    """``channel`` as a memory channel index (HBM pseudo-channels 0..31, DDR banks 32 and
    33: ``harness/operator/memory_plan.py``), or :class:`RuntimeCallError`. The one check
    of every backend (a negative channel gave a negative host-arena address, 256 aliased
    DDR[0]); the card then also refuses a bank its bitstream does not connect."""
    from agentsparse.harness.operator import memory_plan as mp

    try:
        ch = int(channel)
        mp.name_of(ch)
    except (TypeError, ValueError):
        raise RuntimeCallError(
            f"channel {channel!r} is not a memory channel: HBM pseudo-channels "
            f"0..{mp.HBM_CHANNELS - 1}, DDR[k] = {mp.DDR_CHANNEL} + k "
            f"(k < {mp.DDR_BANKS})") from None
    return ch


def call_timeout(cfg: dict[str, Any], default: float) -> float:
    """A call's time limit in seconds: ``cfg["timeout_s"]``, else the backend's ``default``;
    a float (0.5 is half a second on every backend), refused unless positive."""
    t = cfg.get("timeout_s", default)
    try:
        value = float(t)
    except (TypeError, ValueError):
        value = float("nan")
    if not value > 0:  # also NaN
        raise ValueError(f"timeout_s={t!r}: a positive number of seconds")
    return value


def no_soft_reset(what: str) -> str:
    """The message of a ``soft_reset()`` on a kernel built without it, on every backend."""
    return (f"{what} has no soft reset (a kernel built without op_soft_reset: "
            "asp deploy build --soft-reset on the card, soft_reset=True on sim and fastsim)")


def teardown(steps: Iterable[Callable[[], Any]]) -> None:
    """Run every step of a teardown, then raise the first error any of them raised (a
    failed free must not keep the rest, a card's lock among them, from being given back)."""
    first: Exception | None = None
    for step in steps:
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - kept, raised after the other steps
            first = first or exc
    if first is not None:
        raise first


@dataclass(eq=False)  # identity: a buffer is one piece of memory
class Buffer:
    """Backend storage: ``address`` (as the unit sees it), ``channel``, ``nbytes`` and
    ``host`` (a uint8 view of the bytes on the host side)."""

    address: int
    channel: int
    nbytes: int
    host: np.ndarray
    handle: Any = None
    freed: bool = False  # set when the session gives it back to its backend

    def sync_to_device(self, n: int | None = None, offset: int | None = None) -> None:
        pass  # backends override; with ``offset``: exactly [offset, offset + n)

    def sync_from_device(self, n: int | None = None, offset: int | None = None) -> None:
        pass


class Backend:
    name = "?"
    device: Any = None  # what sessions share memory through (None: this backend alone)

    def alloc(self, nbytes: int, channel: int) -> Buffer:
        raise NotImplementedError

    def free(self, buf: Buffer) -> None:
        """Give ``buf`` back. Default: to the backend's host ``arena`` when it has one
        (``hostmem.HostArena``: ``golden``, ``sim``, ``fastsim``); a backend with its own
        memory (the card) overrides this."""
        arena = getattr(self, "arena", None)
        if arena is not None:
            arena.free(buf)

    def fits(self, sizes: dict[int, list[int]], release: list[Buffer] | None = None
             ) -> list[str]:
        """Why allocations ``{channel: [nbytes, ...]}`` would not fit now, after the
        buffers ``release`` are given back (empty: they would, or the backend cannot
        tell)."""
        arena = getattr(self, "arena", None)
        return arena.fits(sizes, release or ()) if arena is not None else []

    def run(self, call: CallPlan) -> dict[str, Any]:
        raise NotImplementedError

    def read_back(self, plan: CallPlan) -> dict[str, bytes]:
        """The bytes of each of ``plan.readback``'s ranges after the call just run.
        Default: the buffers' device memory (the card: the unit wrote it there)."""
        out = {}
        for label, k, off, n, e in plan.readback:
            v = plan.readback_view(k, e)
            v.buf.sync_from_device(n, offset=off)
            out[label] = bytes(v.buf.host[off:off + n])
        return out

    def counters(self) -> dict[str, Any]:
        return {}

    def reset_unit(self) -> dict[str, Any]:
        return {"soft_reset": "nothing to clear"}

    def close(self) -> None:
        pass


class CardTensor:
    """An array placed in card memory (or the backend's stand-in for it)."""

    def __init__(self, sess: Session, buf: Buffer, shape: tuple[int, ...], dtype: Any,
                 layout: str, name: str | None, base: CardTensor | None = None) -> None:
        self._sess, self._buf = sess, buf
        self.shape, self.dtype = tuple(int(s) for s in shape), np.dtype(dtype)
        self.layout, self.name = layout, name
        self._nbytes = lay.nbytes(self.shape, self.dtype, layout, sess.beat_bytes)
        self._base = base  # a view (:meth:`view`): the tensor whose memory it is
        # dropped (garbage-collected) or freed: the buffer goes back to the backend once
        # (a view owns no memory: its base gives the buffer back)
        self._fin = (weakref.finalize(self, _give_back, weakref.ref(sess), sess.backend, buf)
                     if base is None else weakref.finalize(self, lambda: None))

    def view(self, shape: tuple[int, ...] | int, name: str | None = None) -> CardTensor:
        """The same card memory under another shape (no copy): what one unit's signature
        calls ``img [beats, 32]`` and another's ``kv_image [bytes]``, one buffer passed to
        both (a writer and a reader of one image in one kernel). Refused unless both shapes
        lay the bytes out identically: the same dtype, ``row`` layout and byte count, and
        no beat padding in either (every row a whole number of beats, or one dimension).
        The view keeps its base alive; freeing the view frees nothing, freeing the base
        frees the memory under both."""
        if self.freed:
            raise RuntimeCallError(f"tensor {self.name or ''} was freed")
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        bb = self._sess.beat_bytes
        if self.layout != "row":
            raise RuntimeCallError(f"view: a {self.layout!r} tensor (row layout only)")

        def plain(s: tuple[int, ...]) -> bool:  # bytes in C order, no beat padding
            return lay.nbytes(s, self.dtype, "row", bb) == int(np.prod(s)) * self.dtype.itemsize

        if int(np.prod(shp)) != int(np.prod(self.shape)) or not (plain(shp) and plain(self.shape)):
            have = lay.nbytes(self.shape, self.dtype, "row", bb)
            raise RuntimeCallError(
                f"view {shp} of {self.shape} {self.dtype}: the same elements with no beat "
                f"padding in either shape are needed ({have} bytes now)")
        base = self._base or self
        t = CardTensor(self._sess, self._buf, shp, self.dtype, "row", name or self.name,
                       base=base)
        self._sess._tensors.add(t)
        return t

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def address(self) -> int:
        return self._buf.address

    @property
    def channel(self) -> int:
        return self._buf.channel

    @property
    def freed(self) -> bool:
        return self._buf is None or self._buf.freed  # a view: also when its base was freed

    def cpu(self) -> np.ndarray:
        """The array, read back from card memory (exact round trip)."""
        if self.freed:
            raise RuntimeCallError(f"tensor {self.name or ''} was freed")
        self._buf.sync_from_device(self.nbytes)
        return lay.unpack(self._buf.host, self.shape, self.dtype, self.layout,
                          self._sess.beat_bytes)

    numpy = cpu

    def write(self, array: np.ndarray, at: int = 0) -> CardTensor:
        """Write ``array`` into part of this tensor in place and move only those bytes to
        the card (a decode step appending to a resident KV cache). ``row`` layout: rows
        ``at .. at+len(array)-1`` of the leading axis (``array.shape[1:]`` equal to the
        tensor's), or, for a 1-D tensor, elements ``at ..``; ``column`` layout: columns
        ``at ..`` of a 2-D tensor (``array`` is ``[n_out, k]``). The dtype must match.
        Returns the tensor."""
        if self.freed:
            raise RuntimeCallError(f"tensor {self.name or ''} was freed")
        a = np.asarray(array)
        if a.dtype != self.dtype:
            raise RuntimeCallError(f"write: dtype {a.dtype}, the tensor is {self.dtype}")
        bb = self._sess.beat_bytes
        if self.layout == "column":
            if (a.ndim != 2 or a.shape[0] != self.shape[0]
                    or not 0 <= at <= self.shape[1] - a.shape[1]):
                raise RuntimeCallError(f"write: columns [{at}, {at + a.shape[-1]}) of "
                                       f"{self.shape} need an [{self.shape[0]}, k] array")
            rb = lay.row_bytes(self.shape, self.dtype, "column", bb)
            off, n = at * rb, a.shape[1] * rb
            lay.pack_into(self._buf.host[off:off + n], a, "column", bb)
        elif len(self.shape) == 1:
            if a.ndim != 1 or not 0 <= at <= self.shape[0] - a.shape[0]:
                raise RuntimeCallError(f"write: elements [{at}, {at + a.size}) of {self.shape}")
            off, n = at * a.itemsize, a.nbytes
            self._buf.host[off:off + n] = a.astype(a.dtype.newbyteorder("<")).view(np.uint8)
        else:
            if a.shape[1:] != self.shape[1:] or not 0 <= at <= self.shape[0] - a.shape[0]:
                raise RuntimeCallError(f"write: rows [{at}, {at + len(a)}) of {self.shape} "
                                       f"need [k, {', '.join(map(str, self.shape[1:]))}]")
            per = int(np.prod(self.shape[1:-1], dtype=np.int64))  # rows per leading index
            rb = lay.row_bytes(self.shape, self.dtype, "row", bb)
            off, n = at * per * rb, a.shape[0] * per * rb
            lay.pack_into(self._buf.host[off:off + n], a, "row", bb)
        self._buf.sync_to_device(n, offset=off)
        if getattr(self, "_loaded", None) is not None:
            self._loaded = WRITTEN  # Session.load compares contents no more (it refuses)
        return self

    def free(self) -> None:
        if self._buf is not None:
            self._sess._forget(self)
            self._buf = None
            self._fin()

    def __repr__(self) -> str:
        where = "freed" if self.freed else f"{self.address:#x} ch{self.channel}"
        return (f"CardTensor({self.name or '-'}, {self.shape}, {self.dtype}, "
                f"{self.layout}, {where})")


def _give_back(sess_ref: Any, backend: Backend, buf: Buffer) -> None:
    """A card tensor's finalizer: its buffer back to the backend (once; nothing after the
    session closed, which gave every buffer back)."""
    sess = sess_ref()
    if buf.freed or (sess is not None and sess._closed):
        return
    if sess is not None:
        sess._plans.clear()  # cached plans may point at the buffer
    buf.freed = True
    backend.free(buf)


class _View:
    """What a call plan keeps of an operand: its buffer and geometry, without keeping the
    caller's card tensor alive (a dropped tensor must free its memory)."""

    __slots__ = ("buf", "shape", "dtype", "layout", "beat_bytes")

    def __init__(self, buf: Buffer, shape: tuple[int, ...], dtype: Any, layout: str,
                 beat_bytes: int) -> None:
        self.buf, self.shape, self.dtype = buf, tuple(shape), np.dtype(dtype)
        self.layout, self.beat_bytes = layout, beat_bytes

    @property
    def freed(self) -> bool:
        return self.buf.freed

    @property
    def nbytes(self) -> int:
        return lay.nbytes(self.shape, self.dtype, self.layout, self.beat_bytes)

    def cpu(self) -> np.ndarray:
        if self.buf.freed:
            raise RuntimeCallError("an operand tensor was freed")
        self.buf.sync_from_device(self.nbytes)
        return lay.unpack(self.buf.host, self.shape, self.dtype, self.layout, self.beat_bytes)


@dataclass
class CallPlan:
    """One call as the backend sees it: the unit, the slot parameters, the operand-table
    entries (``(buffer or None, bytes)`` per entry), the output buffer and capacity, the
    frame geometry, cfg_user, and the host arrays for the golden model."""

    unit: op_units.OperatorUnit
    unit_params: dict[str, Any]
    p: dict[str, Any]
    frames: int
    frame_bytes: int
    out_frame_bytes: int
    cfg_user: int
    entries: list[tuple[Buffer | None, int]]
    out: Buffer
    out_capacity: int
    out_shape: tuple[int, ...]
    out_dtype: np.dtype
    operand_specs: list[dict[str, Any]]
    operand_tensors: list[_View | None]
    cfg: dict[str, Any] = field(default_factory=dict)
    # engine arrays: per engine, its operand-table entries 1..3 (buffer or None, bytes),
    # and its resident operands' views in signature order (None for the stream)
    engine_tables: list[list[tuple[Buffer | None, int]]] | None = None
    engine_views: list[list[_View | None]] | None = None
    # resident ranges read back after this call: (label, operand index, offset, bytes,
    # engine or None); an engine array's ranges are read from every engine's own image
    readback: list[tuple[str, int, int, int, int | None]] = field(default_factory=list)
    # the unit writes its resident memory (a write port, or a golden_resident): after the
    # call its resident operands hold what it wrote, on every backend (Session.call)
    writes: bool = False

    def resident_views(self) -> list[tuple[int, int | None, _View]]:
        """``(operand index, engine or None, view)`` of every resident operand of the call
        (an engine array's per engine)."""
        out: list[tuple[int, int | None, _View]] = []
        for k, spec in enumerate(self.operand_specs):
            if spec["role"] != "resident":
                continue
            if self.engine_views is None:
                if self.operand_tensors[k] is not None:
                    out.append((k, None, self.operand_tensors[k]))  # type: ignore[arg-type]
            else:
                out += [(k, e, ev[k]) for e, ev in enumerate(self.engine_views)
                        if ev[k] is not None]
        return out

    def out_region_bytes(self, frames: int) -> int:
        """The output region every backend programs (``OUT_BYTES``) for ``frames`` frames:
        exactly the output they produce, not the buffer's capacity (pools are 4 KiB or
        more). The shell drops beats beyond it (``rtl/op_out_gate.sv``) and counts every
        beat the unit gave in RESULT, which is checked against the same number, so a call
        that passes writes nothing beyond its output on any backend."""
        return int(frames) * self.out_frame_bytes

    def readback_view(self, k: int, engine: int | None) -> _View:
        v = self.operand_tensors[k] if engine is None else \
            (self.engine_views or [])[engine][k]
        assert v is not None
        return v

    def readback_ranges(self) -> list[tuple[str, int, int]]:
        """``(label, address, bytes)`` of each range :attr:`readback` names."""
        return [(label, self.readback_view(k, e).buf.address + off, n)
                for label, k, off, n, e in self.readback]

    def _kw(self, fn: Any) -> dict[str, Any]:
        sig = inspect.signature(fn)
        if any(q.kind is q.VAR_KEYWORD for q in sig.parameters.values()):
            return dict(self.unit_params)
        return {k: v for k, v in self.unit_params.items() if k in sig.parameters}

    def _arrays(self) -> list[Any]:
        arrays = [t.cpu() if t is not None else None for t in self.operand_tensors]
        while arrays and arrays[-1] is None:  # trailing optional operands left out
            arrays.pop()
        return arrays

    def golden_readback(self) -> dict[str, bytes]:
        """The bytes of each :attr:`readback` range in the unit's golden image
        (``golden_resident``) of the operands as they are in memory now; an engine's
        range from engine k's frames (k, k + n, ...) on its own operands."""
        want = {(k, e) for _, k, _, _, e in self.readback}
        images = self.golden_images(want, strict=True)
        return {label: bytes(images[(k, e)][off:off + n])
                for label, k, off, n, e in self.readback}

    def golden_images(self, which: set[tuple[int, int | None]] | None = None,
                      strict: bool = False) -> dict[tuple[int, int | None], np.ndarray]:
        """The unit's golden image (``golden_resident``) of resident operands after the
        call, from the operands as they are in memory now: ``{(operand index, engine or
        None): bytes in the operand's layout}``, for the ``(k, e)`` in ``which`` (default:
        every resident operand ``golden_resident`` gives). ``strict``: an operand of
        ``which`` it does not give raises."""
        fn = self.unit.golden_resident
        if fn is None:
            raise RuntimeCallError(f"{self.unit.name} has no golden_resident (the resident "
                                   "image after a call): nothing to judge a read-back against")
        if which is None:
            which = {(k, e) for k, e, _ in self.resident_views()}
        arrays, kw = self._arrays(), self._kw(fn)
        cache: dict[int | None, dict[str, Any]] = {}
        out: dict[tuple[int, int | None], np.ndarray] = {}
        for k, e in sorted(which, key=lambda t: (t[1] is not None, t[1] or 0, t[0])):
            if e not in cache:
                if e is None:
                    cache[e] = fn(*arrays, **kw)
                else:
                    n_eng = len(self.engine_views or [])
                    own = [v.cpu() if v is not None and spec["role"] != "stream" else None
                           for spec, v in zip(self.operand_specs, (self.engine_views or [])[e],
                                              strict=True)]
                    ops = [arrays[0][e::n_eng], *own[1:]]
                    while ops and ops[-1] is None:
                        ops.pop()
                    cache[e] = fn(*ops, **kw)
            after = cache[e]
            spec, v = self.operand_specs[k], self.readback_view(k, e)
            if spec["name"] not in after:
                if not strict:
                    continue  # an operand the unit does not write
                raise RuntimeCallError(f"{self.unit.name}.golden_resident gives no "
                                       f"{spec['name']!r} (it gives {sorted(after)})")
            a = np.asarray(after[spec["name"]])
            if a.size != int(np.prod(v.shape)):
                raise RuntimeCallError(f"golden_resident's {spec['name']} has {a.size} "
                                       f"elements, the operand {v.shape}")
            out[(k, e)] = np.frombuffer(lay.to_bytes(a.astype(v.dtype).reshape(v.shape),
                                                     v.layout, v.beat_bytes), dtype=np.uint8)
        return out

    def golden(self) -> np.ndarray:
        """The golden output from the operands as they are in memory now."""
        arrays = self._arrays()
        fn = self.unit.golden
        kw = self._kw(fn)
        if self.engine_views is not None:
            from agentsparse.harness.operator import engines as eng

            images = [[v.cpu() if v is not None else None
                       for spec, v in zip(self.operand_specs, ev, strict=True)
                       if spec["role"] != "stream"] for ev in self.engine_views]
            for im in images:
                while im and im[-1] is None:
                    im.pop()
            y = eng.per_engine_golden(fn, arrays[0], images, len(images), **kw)
        else:
            y = fn(*arrays, **kw)
        if isinstance(y, dict):
            y = y["out"]
        y = np.asarray(y)
        out = y.astype(self.out_dtype)
        if not np.array_equal(out.astype(np.int64), y.astype(np.int64)):
            raise RuntimeCallError(f"golden output of {self.unit.name} does not fit "
                                   f"{self.out_dtype}")
        return out.reshape(self.out_shape)


@dataclass
class _Bound:
    """A call's operands checked against the signature (nothing staged yet)."""

    up: dict[str, Any]  # unit parameters of this call (the session's + per-call ones)
    shp: dict[str, Any]  # shape symbols that name parameters (derived ones included)
    frames: int
    sym: dict[str, int]
    out_shape: tuple[int, ...]
    out_dtype: np.dtype
    out_bytes: int


class Session:
    """``runtime.open(...)`` returns one; see the package docstring."""

    def __init__(self, backend: Backend, unit: op_units.OperatorUnit,
                 unit_params: dict[str, Any], slot_overrides: dict[str, Any] | None = None
                 ) -> None:
        self.backend = backend
        self.unit = unit
        self._given = dict(unit_params or {})
        self.unit_params = unit.params(self._given)
        # Shape symbols that name parameters, with the derived ones when the unit has them.
        self.shape_params = self._shape_params(self.unit_params)
        self.p = _placement(op_units.slot_params(slot_overrides),
                            getattr(backend, "port_channels", None))
        self.beat_bytes = self.p["BEAT_BYTES"]
        self.last_timing: dict[str, float] = {}
        self.last_readback: dict[str, bytes] = {}  # call(readback=...): label -> bytes
        self._readback_req: Any = None
        self._tensors: weakref.WeakSet[CardTensor] = weakref.WeakSet()
        self._named: weakref.WeakValueDictionary[str, CardTensor] = \
            weakref.WeakValueDictionary()
        self._pools: dict[tuple[str, int], Buffer] = {}
        self._res_rr = itertools.cycle(self.p["RES_CHANNELS"])
        self._empty_rr = itertools.cycle(self.p.get("EMPTY_CHANNELS", (1, 3)))
        self._closed = False
        self._plans: dict[tuple[Any, ...], tuple[Any, ...]] = {}  # call plans, reused
        self._per_call: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
        self.calls = 0
        es = getattr(backend, "engine_spec", None)
        #: the unit as an engine array, ``{"n", "pcs"}``, or None (module doc)
        self.engines: dict[str, Any] | None = (
            {"n": int(es["n"]), "pcs": [int(c) for c in es["pcs"]],
             **({"dispatch": str(es["dispatch"])} if es.get("dispatch") not in
                (None, "rotation") else {})} if es else None)

    @property
    def writes(self) -> bool:
        """The unit writes its resident memory (:func:`unit_writes`): after each call its
        resident operands hold what it wrote, on every backend."""
        w = getattr(self, "_writes", None)
        if w is None:
            w = self._writes = unit_writes(self.unit)
        return w

    def _shape_params(self, up: dict[str, Any]) -> dict[str, Any]:
        return dict(self.unit.derive(up)) if self.unit.derive else dict(up)

    def call_params(self, params: dict[str, Any] | None) -> tuple[dict[str, Any],
                                                                  dict[str, Any]]:
        """``(unit parameters, shape parameters)`` of a call with per-call ``params``
        (``None``: the session's). Only the unit's run-time parameters
        (``unit.per_call``) may differ from the session's."""
        if not params:
            return self.unit_params, self.shape_params
        key = tuple(sorted((str(k), repr(v)) for k, v in params.items()))
        hit = self._per_call.get(key)
        if hit is not None:
            return hit
        per = self.per_call_names()
        bad = sorted(set(params) - per)
        if bad:
            fixed = "fixed by the session (by the bitstream on the card)"
            raise RuntimeCallError(
                f"{self.unit.name}: parameters {bad} are not run-time parameters of the unit "
                f"({fixed}); per call: {sorted(per) or 'none'}")
        up = self.unit.params({**self._given, **params})
        out = (up, self._shape_params(up))
        self._per_call[key] = out
        return out

    def per_call_names(self) -> set[str]:
        """The unit's run-time parameters: ``unit.per_call``, else (a unit that only names
        what its bitstream fixes, ``build_keys``) every other parameter."""
        if self.unit.per_call:
            return set(self.unit.per_call)
        if self.unit.build_keys:
            return set(self.unit.param_defaults) - set(self.unit.build_keys)
        return set()

    # -- tensors ---------------------------------------------------------------------
    def _resolve_layout(self, layout: str | None) -> str:
        if layout is None:
            return "row"
        for spec in self.unit.operands:
            if spec["name"] == layout:
                return spec["layout"]
        return layout

    def _tensor(self, buf: Buffer, shape: tuple[int, ...], dtype: Any, layout: str,
                name: str | None) -> CardTensor:
        t = CardTensor(self, buf, shape, dtype, layout, name)
        self._tensors.add(t)
        return t

    def to(self, array: np.ndarray, name: str | None = None, layout: str | None = None,
           channel: int | None = None) -> CardTensor:
        """Host -> card: a new card tensor holding ``array`` in ``layout`` (``row``,
        ``column``, or an operand name of the unit: that operand's layout)."""
        self._check_open()
        a = np.asarray(array)
        if not np.issubdtype(a.dtype, np.integer):
            raise TypeError(f"card tensors hold integers; got {a.dtype}")
        lt = self._resolve_layout(layout)
        n = lay.nbytes(a.shape, a.dtype, lt, self.beat_bytes)
        ch = next(self._res_rr) if channel is None else check_channel(channel)
        buf = self.backend.alloc(n, ch)
        lay.pack_into(buf.host, a, lt, self.beat_bytes)
        buf.sync_to_device(n)
        return self._tensor(buf, a.shape, a.dtype, lt, name)

    def empty(self, shape: tuple[int, ...], dtype: Any, name: str | None = None,
              channel: int | None = None, layout: str = "row") -> CardTensor:
        """An uninitialised card tensor (an output that stays on the card)."""
        self._check_open()
        n = lay.nbytes(tuple(shape), dtype, layout, self.beat_bytes)
        ch = next(self._empty_rr) if channel is None else check_channel(channel)
        return self._tensor(self.backend.alloc(n, ch), tuple(shape), dtype, layout, name)

    def load(self, name: str, w: np.ndarray, channel: int | None = None) -> CardTensor:
        """Resident data (idempotent by name): ``to(w, name, layout=<the unit's first
        resident operand>)``; loading the same name again with the same contents returns
        the same handle while the caller holds it (a dropped handle frees its memory; a
        later ``load`` uploads again). The same name with another shape, dtype or other
        contents raises (``t.write`` changes a loaded tensor; ``free()`` it to reuse the
        name): it used to return the earlier tensor, so a loop reusing a name got the
        first weights silently. The contents are compared by a hash of the host array; a
        tensor changed by ``write`` since it was loaded is refused under its name."""
        a = np.asarray(w)
        t = self._named.get(name)
        if t is not None and not t.freed:
            if t.shape != tuple(a.shape) or t.dtype != a.dtype:
                raise ValueError(f"{name!r} is loaded with shape {t.shape} {t.dtype}")
            if getattr(t, "_loaded", None) is WRITTEN:
                raise ValueError(f"{name!r} was changed by write() since it was loaded: its "
                                 "contents are not known here (free it to load again)")
            if getattr(t, "_loaded", None) != _digest(a):
                raise ValueError(f"{name!r} is loaded with other contents (free it to load "
                                 "new contents under this name, or use t.write)")
            return t
        res = [s for s in self.unit.operands if s["role"] == "resident"]
        t = self.to(a, name=name, layout=res[0]["layout"] if res else "row",
                    channel=channel)
        t._loaded = _digest(a)  # type: ignore[attr-defined]
        self._named[name] = t
        return t

    def replicate(self, array: np.ndarray, name: str | None = None,
                  layout: str | None = None) -> EngineTensor:
        """An engine array's resident operand: a copy of ``array`` on every engine's
        pseudo-channel (one upload per engine)."""
        e = self._need_engines()
        return EngineTensor([self.to(array, name=None if name is None else f"{name}/e{k}",
                                     layout=layout, channel=c)
                             for k, c in enumerate(e["pcs"])], replicated=True)

    def per_engine(self, arrays: list[np.ndarray], name: str | None = None,
                   layout: str | None = None) -> EngineTensor:
        """An engine array's resident operand, one image per engine (``arrays[k]`` on
        engine k's pseudo-channel)."""
        e = self._need_engines()
        if e.get("dispatch") == "least-loaded":
            raise RuntimeCallError(LL_SAME)
        if len(arrays) != e["n"]:
            raise RuntimeCallError(f"{e['n']} engines need {e['n']} images, got {len(arrays)}")
        return EngineTensor([self.to(a, name=None if name is None else f"{name}/e{k}",
                                     layout=layout, channel=c)
                             for k, (a, c) in enumerate(zip(arrays, e["pcs"], strict=True))])

    def _need_engines(self) -> dict[str, Any]:
        if self.engines is None:
            raise RuntimeCallError(f"{self.unit.name} is not an engine array on this backend "
                                   "(sim/fastsim: engines=N; the card: a bitstream built with "
                                   "--engines)")
        return self.engines

    def _forget(self, t: CardTensor) -> None:
        """``t`` is being freed: no session table refers to it any more."""
        self._plans.clear()
        self._tensors.discard(t)
        if t.name is not None and self._named.get(t.name) is t:
            del self._named[t.name]

    def _free_buf(self, buf: Buffer) -> None:
        if not buf.freed:
            buf.freed = True
            self.backend.free(buf)

    def release_staging(self) -> None:
        """Give the staging pools back to the backend (the next call stages again). A
        session kept open between calls on a host-memory backend frees them so another
        session of the process (the golden reference) finds the memory."""
        self._plans.clear()
        for buf in self._pools.values():
            self._free_buf(buf)
        self._pools.clear()

    def _pool(self, key: str, nbytes: int, channel: int) -> Buffer:
        """A reused staging buffer, sized up (doubling) when a call needs more."""
        buf = self._pools.get((key, channel))
        if buf is None or buf.nbytes < nbytes:
            self._plans.clear()  # cached plans may point at the old buffer
            if buf is not None:
                self._free_buf(buf)
                del self._pools[(key, channel)]
            buf = self.backend.alloc(_pool_size(nbytes), channel)
            self._pools[(key, channel)] = buf
        return buf

    # -- calls -----------------------------------------------------------------------
    def _bind(self, d: Any, actual: int, sym: dict[str, int], where: str,
              deferred: list[tuple[str, int, str]], shp: dict[str, Any]) -> None:
        """Check one shape entry against ``actual``: an integer, a parameter (or a derived
        one) of the unit, a free symbol (bound by its first operand, then checked: the
        cache length of an attention call), or a product ``"16*n_blk"`` (checked once its
        factors are known; solves its one free factor)."""
        if isinstance(d, int):
            if d != actual:
                raise RuntimeCallError(f"{where}: {d} expected, got {actual}")
        elif "*" in d:
            deferred.append((d, actual, where))
        elif d in shp:
            if int(shp[d]) != actual:
                raise RuntimeCallError(f"{where}: {d} is {shp[d]} for this call, got "
                                       f"{actual}")
        elif sym.setdefault(d, actual) != actual:
            raise RuntimeCallError(f"{where}: {d}={actual}, another operand has "
                                   f"{d}={sym[d]}")

    @staticmethod
    def _products(sym: dict[str, int], deferred: list[tuple[str, int, str]],
                  shp: dict[str, Any]) -> None:
        for d, actual, where in deferred:
            known, free = 1, []
            for f in (x.strip() for x in d.split("*")):
                if f.isdigit():
                    known *= int(f)
                elif f in shp:
                    known *= int(shp[f])
                elif f in sym:
                    known *= sym[f]
                else:
                    free.append(f)
            if len(free) > 1:
                raise RuntimeCallError(f"{where}: {d} has two unbound symbols {free}")
            if free:
                if actual % known:
                    raise RuntimeCallError(f"{where}: {actual} is not a multiple of {known} "
                                           f"({d})")
                sym[free[0]] = actual // known
            elif known != actual:
                raise RuntimeCallError(f"{where}: {d} = {known}, got {actual}")

    def _resolve(self, d: Any, sym: dict[str, int], shp: dict[str, Any]) -> int:
        if isinstance(d, int):
            return d
        if "*" in d:
            n = 1
            for f in (x.strip() for x in d.split("*")):
                n *= self._resolve(int(f) if f.isdigit() else f, sym, shp)
            return n
        if d in sym:
            return sym[d]
        if d in shp:
            return int(shp[d])
        raise RuntimeCallError(f"shape symbol {d!r} of {self.unit.name}: not a parameter "
                               "and not bound by any operand of this call")

    def _dtypes(self, d: str, up: dict[str, Any] | None = None) -> list[np.dtype]:
        """The dtypes an operand may have (``"int8|int16"``, or a parameter naming one)."""
        up = self.unit_params if up is None else up
        return [np.dtype(up.get(x, x)) for x in str(d).split("|")]

    def _dtype(self, d: str, up: dict[str, Any] | None = None) -> np.dtype:
        return self._dtypes(d, up)[0]

    def _check_operands(self, given: list[Any], params: dict[str, Any] | None) -> _Bound:
        """Check the operands against the signature at this call's parameters and bind
        the shape symbols; nothing is staged."""
        up, shp = self.call_params(params)
        specs = self.unit.operands
        required = [s for s in specs if not s.get("optional")]
        if not len(required) <= len(given) <= len(specs):
            raise RuntimeCallError(
                f"{self.unit.name} takes {len(required)}..{len(specs)} operands "
                f"({', '.join(s['name'] for s in specs)}), got {len(given)}")
        frames = None
        sym: dict[str, int] = {}  # free shape symbols bound by this call's operands
        deferred: list[tuple[str, int, str]] = []
        for k, spec in enumerate(specs):
            v = given[k] if k < len(given) else None
            if v is None:
                if not spec.get("optional"):
                    raise RuntimeCallError(f"operand {spec['name']} is required")
                continue
            where = f"operand {spec['name']} of {self.unit.name}"
            vals = self._engine_values(spec, v)
            for j, w in enumerate(vals):  # engine 0 binds the symbols; the others alike
                shape = tuple(w.shape)
                if spec["role"] == "stream":
                    frames = shape[0] if shape else None
                vdt = np.dtype(w.dtype if isinstance(w, CardTensor | _ShapeOnly)
                               else np.asarray(w).dtype)
                dts = self._dtypes(spec["dtype"], up)
                ew = where + (f", engine {j}" if len(vals) > 1 else "")
                if len(shape) != len(spec["shape"]) or vdt not in dts:
                    raise RuntimeCallError(
                        f"{ew}: expected {'|'.join(str(x) for x in dts)} {spec['shape']}, "
                        f"got {vdt} {shape}")
                if j == 0:
                    for d, n in zip(spec["shape"], shape, strict=True):
                        self._bind(d, int(n), sym, f"{ew}, {d}", deferred, shp)
                else:
                    own = dict(sym)
                    for d, n in zip(spec["shape"], shape, strict=True):
                        if isinstance(d, str) and "*" not in d and d not in shp:
                            own.pop(d, None)  # a free symbol (an image's size) may differ
                        self._bind(d, int(n), own, f"{ew}, {d}", [], shp)
        if frames is None:
            raise RuntimeCallError(f"{self.unit.name}: no stream operand")
        self._products(sym, deferred, shp)
        ospec = self.unit.out
        out_shape = tuple(self._resolve(d, sym, shp) for d in ospec["shape"])
        out_dt = self._dtype(ospec["dtype"], up)
        return _Bound(up, shp, frames, sym, out_shape, out_dt,
                      lay.nbytes(out_shape, out_dt, ospec["layout"], self.beat_bytes))

    def call(self, *operands: Any, out: Any = None, cfg: dict[str, Any] | None = None,
             resident: CardTensor | None = None, params: dict[str, Any] | None = None,
             readback: Any = None) -> Any:
        """Run the unit on ``operands`` (card tensors, or host arrays moved through a
        pooled buffer). ``out=None`` returns a host array; ``out="card"`` or a card tensor
        leaves the result on the card and returns its handle. ``params``: run-time
        parameters of the unit for this call only (``unit.per_call``). ``readback``:
        resident ranges to read back after the call into :attr:`last_readback` (module
        doc: ``{label: (operand, offset, bytes)}`` or a list of operand names)."""
        self._check_open()
        rec = getattr(self, "_recorder", None)  # sess.program(): recorded, not run
        if rec is not None and not rec.capturing:
            if readback:
                raise RuntimeCallError("readback in a sequencer program is not supported")
            return rec.record(self, operands, out=out, cfg=cfg, resident=resident, params=params)
        self._readback_req = readback
        t0 = time.perf_counter()
        cfg = dict(cfg or {})
        allowed = RUNTIME_CFG_KEYS | set(self.unit.signature.get("cfg_keys", ()))
        bad = sorted(set(cfg) - allowed)
        if bad:
            raise ValueError(f"unknown cfg keys {bad}; accepted: {sorted(allowed)}")
        if "timeout_s" in cfg:
            call_timeout(cfg, 1.0)  # refused alike on every backend
        given = list(operands) + ([resident] if resident is not None else [])
        key = self._plan_key(given, out, params)
        hit = self._plans.get(key) if key is not None else None
        if hit is not None:
            return self._run_cached(hit, given, cfg, t0)
        b = self._check_operands(given, params)
        specs = self.unit.operands
        views: list[_View | None] = []
        # host operands through pools: (operand, engine or None, buffer, layout, bytes)
        staged: list[tuple[int, int | None, Buffer, str, int]] = []
        stage_ns = 0
        # memory first: refuse before staging when the pools this call needs cannot fit
        why = self._fit_problems([(given, b, out)])
        if why:
            raise RuntimeCallError(f"{self.unit.name}: this call does not fit in the "
                                   f"{self.backend.name} backend's memory: {'; '.join(why)}")
        e = self.engines
        eviews: list[list[_View | None]] | None = (
            [[None] * len(specs) for _ in range(e["n"])] if e else None)
        for k, spec in enumerate(specs):
            v = given[k] if k < len(given) else None
            if v is None:
                views.append(None)
                continue
            per_engine = eviews is not None and spec["role"] == "resident"
            vals = self._engine_values(spec, v)
            got: list[_View] = []
            for j, w in enumerate(vals):
                if isinstance(w, CardTensor):
                    if not per_engine:  # engine tensors: checked against pcs above
                        self._check_reach(w, "in" if spec["role"] == "stream" else "res",
                                          f"operand {spec['name']}")
                    got.append(self._tensor_view(w, spec))
                    continue
                a = np.ascontiguousarray(w)
                n = lay.nbytes(a.shape, a.dtype, spec["layout"], self.beat_bytes)
                ch = e["pcs"][j] if per_engine else self._stage_channel(k, spec)
                buf = self._pool(f"opnd{k}e{j}" if per_engine else f"opnd{k}", n, ch)
                staged.append((k, j if per_engine else None, buf, spec["layout"], n))
                s0 = time.perf_counter_ns()
                lay.pack_into(buf.host, a, spec["layout"], self.beat_bytes)
                buf.sync_to_device(n)
                stage_ns += time.perf_counter_ns() - s0
                got.append(_View(buf, a.shape, a.dtype, spec["layout"], self.beat_bytes))
            if per_engine:
                assert eviews is not None
                for j, view in enumerate(got):
                    eviews[j][k] = view
                views.append(None)  # the shell's entry stays empty; each engine has its own
            else:
                views.append(got[0])
        ospec = self.unit.out
        if out is None:
            obuf, otensor = self._pool("out", b.out_bytes, self.p["OUT_CHANNEL"]), None
            capacity = obuf.nbytes
        else:
            otensor = self.empty(b.out_shape, b.out_dtype) if isinstance(out, str) else out
            if not isinstance(otensor, CardTensor) or otensor.freed:
                raise RuntimeCallError("out must be None, 'card' or a live card tensor")
            if otensor.shape != b.out_shape or otensor.dtype != b.out_dtype \
                    or otensor.layout != ospec["layout"]:
                raise RuntimeCallError(f"out tensor must be {b.out_dtype} {b.out_shape} "
                                       f"{ospec['layout']}; got {otensor}")
            if not self._shares(otensor):
                raise RuntimeCallError(f"out of {self.unit.name}: a card tensor of a session "
                                       "on other memory (another card, bitstream or backend)")
            self._check_reach(otensor, "out", "out")
            obuf, capacity = otensor._buf, otensor.nbytes
        stream_spec = next(s for s in specs if s["role"] == "stream")
        sv = given[specs.index(stream_spec)]
        frame_bytes = lay.row_bytes(tuple(sv.shape), sv.dtype, stream_spec["layout"],
                                    self.beat_bytes)
        n_entries = self.p["N_OPND"]
        entries: list[tuple[Buffer | None, int]] = [(None, 0)] * n_entries
        for spec, t in zip(specs, views, strict=True):
            if t is not None:
                entries[spec["opnd"]] = (t.buf, t.nbytes)
        present = {s["name"] for k, s in enumerate(specs)
                   if (given[k] if k < len(given) else None) is not None}
        tables = None
        if eviews is not None:
            tables = [[(None, 0)] * (n_entries - 1) for _ in eviews]
            for j, ev in enumerate(eviews):
                for spec, t in zip(specs, ev, strict=True):
                    if t is not None:
                        tables[j][spec["opnd"] - 1] = (t.buf, t.nbytes)
        plan = CallPlan(
            unit=self.unit, unit_params=b.up, p=self.p, frames=b.frames,
            frame_bytes=frame_bytes,
            out_frame_bytes=lay.row_bytes(b.out_shape, b.out_dtype, ospec["layout"],
                                          self.beat_bytes),
            cfg_user=self.unit.cfg_user(b.up, self.p, present), entries=entries,
            out=obuf, out_capacity=capacity, out_shape=b.out_shape, out_dtype=b.out_dtype,
            operand_specs=specs, operand_tensors=views, cfg=cfg,
            engine_tables=tables, engine_views=eviews, writes=self.writes)
        if eviews is not None:  # the golden model needs the stream as an array
            plan.operand_tensors = views
        oref = weakref.ref(otensor) if otensor is not None else None
        entry = (plan, staged, oref, b.out_bytes, ospec["layout"])
        if key is not None and not isinstance(out, str):
            self._plans[key] = entry
        return self._finish(entry, t0, stage_ns)

    def _check_reach(self, t: CardTensor, port: str, what: str) -> None:
        """Refuse a card tensor on a channel the master reading (writing) it cannot reach:
        a kernel linked with ``--bind`` (the backend's ``port_channels``); on the default
        binding every channel the session places on is reached, and nothing is checked."""
        ports = getattr(self.backend, "port_channels", None)
        if not ports or t.channel in ports[port]:
            return
        from agentsparse.harness.operator import memory_plan as mp

        reach = ", ".join(mp.name_of(c) for c in ports[port])
        raise RuntimeCallError(f"{what} of {self.unit.name}: the tensor is on "
                               f"{mp.name_of(t.channel)}, the {port!r} master reaches "
                               f"{reach} only (this kernel's --bind)")

    def _tensor_view(self, v: CardTensor, spec: dict[str, Any]) -> _View:
        where = f"operand {spec['name']} of {self.unit.name}"
        if v.freed:
            raise RuntimeCallError(f"operand {spec['name']}: tensor was freed")
        if not self._shares(v):
            raise RuntimeCallError(f"{where}: a card tensor of a session on other "
                                   "memory (another card, bitstream or backend)")
        if v.layout != spec["layout"]:
            raise RuntimeCallError(
                f"operand {spec['name']} needs layout {spec['layout']!r}, the "
                f"tensor is {v.layout!r} (sess.to(..., layout={spec['layout']!r}))")
        return _View(v._buf, v.shape, v.dtype, v.layout, self.beat_bytes)

    def _engine_values(self, spec: dict[str, Any], v: Any) -> list[Any]:
        """A resident operand of an engine array as one value per engine (a host array is
        the same image for every engine); any other operand as itself."""
        e = self.engines
        if e is None or spec["role"] != "resident":
            if isinstance(v, EngineTensor | list | tuple):
                raise RuntimeCallError(f"operand {spec['name']}: one value per engine is for "
                                       "the resident operands of an engine array")
            return [v]
        n = e["n"]
        if e.get("dispatch") == "least-loaded" and (
                isinstance(v, list | tuple) or (isinstance(v, EngineTensor)
                                                and not v.replicated)):
            raise RuntimeCallError(f"operand {spec['name']}: {LL_SAME}")
        if isinstance(v, EngineTensor):
            v = v.tensors
        if isinstance(v, list | tuple):
            if len(v) != n:
                raise RuntimeCallError(f"operand {spec['name']}: {n} engines, {len(v)} values")
            vals = list(v)
        elif isinstance(v, CardTensor):
            if n != 1:
                raise RuntimeCallError(
                    f"operand {spec['name']}: a card tensor sits on one channel; an array of "
                    f"{n} engines needs one per engine (sess.replicate, sess.per_engine) or a "
                    "host array")
            vals = [v]
        else:
            vals = [v] * n
        for j, w in enumerate(vals):
            if isinstance(w, CardTensor) and w.channel != e["pcs"][j]:
                raise RuntimeCallError(
                    f"operand {spec['name']}, engine {j}: the tensor is on {_mem_name(w.channel)}, "
                    f"engine {j} reads {_mem_name(e['pcs'][j])} only")
        return vals

    def _stage_channel(self, k: int, spec: dict[str, Any]) -> int:
        return self.p["IN_CHANNEL"] if spec["role"] == "stream" else \
            self.p["RES_CHANNELS"][k % len(self.p["RES_CHANNELS"])]

    def _call_needs(self, given: list[Any], b: _Bound, out: Any,
                    pools: dict[tuple[str, int], int]) -> list[int]:
        """Bytes of the new ``out="card"`` tensor a call makes (in a list), with
        ``pools`` (staging pool -> its size) grown to what the call needs."""
        def grow(key: tuple[str, int], n: int) -> None:
            if pools.get(key, 0) < n:
                pools[key] = _pool_size(n)

        e = self.engines
        for k, spec in enumerate(self.unit.operands):
            v = given[k] if k < len(given) else None
            if v is None:
                continue
            per_engine = e is not None and spec["role"] == "resident"
            for j, w in enumerate(self._engine_values(spec, v)):
                if isinstance(w, CardTensor):
                    continue
                n = lay.nbytes(tuple(w.shape), np.dtype(w.dtype), spec["layout"],
                               self.beat_bytes)
                if per_engine:
                    grow((f"opnd{k}e{j}", e["pcs"][j]), n)
                else:
                    grow((f"opnd{k}", self._stage_channel(k, spec)), n)
        if out is None:
            grow(("out", self.p["OUT_CHANNEL"]), b.out_bytes)
        return [b.out_bytes] if isinstance(out, str) else []

    def _fit_problems(self, entries: list[tuple[list[Any], _Bound, Any]]) -> list[str]:
        """Why these calls' new memory would not fit: the staging pools grown to their
        largest operand (a pool that grows gives its old buffer back first) and every
        ``out="card"`` result (on channel 1, the first ``empty`` channel: an upper bound
        on one channel)."""
        pools = {k: v.nbytes for k, v in self._pools.items()}
        before = dict(pools)
        cards: list[int] = []
        for given, b, out in entries:
            cards += self._call_needs(given, b, out, pools)
        need: dict[int, list[int]] = {}
        release = []
        for key, n in pools.items():
            if before.get(key) != n:
                need.setdefault(key[1], []).append(n)
                if key in self._pools:
                    release.append(self._pools[key])
        if cards:
            need.setdefault(self.p.get("EMPTY_CHANNELS", (1,))[0], []).extend(cards)
        return self.backend.fits(need, release) if need else []

    def check_fit(self, calls: list[Any]) -> None:
        """Raise :class:`RuntimeCallError` when ``calls`` (as :meth:`call_many` takes them:
        tuples of operands or dicts of ``call``'s arguments; host arrays, card tensors or
        :class:`ShapeOnly` stand-ins) would not fit in the backend's memory beside what the
        session holds now. Nothing is allocated or run. A backend that cannot tell (the
        card) passes."""
        self._check_open()
        entries = []
        for c in calls:
            kw = dict(c) if isinstance(c, dict) else {"operands": c}
            given = list(kw.get("operands", ())) + (
                [kw["resident"]] if kw.get("resident") is not None else [])
            entries.append((given, self._check_operands(given, kw.get("params")),
                            kw.get("out")))
        why = self._fit_problems(entries)
        if why:
            raise RuntimeCallError(f"{self.unit.name}: {len(calls)} calls do not fit in the "
                                   f"{self.backend.name} backend's memory: {'; '.join(why)}")

    def call_many(self, calls: list[Any], out: Any = None, procs: int | None = None
                  ) -> list[Any]:
        """``call`` on each entry of ``calls`` (a tuple of operands, or a dict of
        ``call``'s keyword arguments with the operands under ``"operands"``), in order.
        A backend that can (``fastsim``) prepares them all and simulates them together over
        ``procs`` processes, with the results it would give one by one; the others call
        one by one. The calls' memory is checked before the first one runs
        (:meth:`check_fit`)."""
        def one(c: Any) -> Any:
            if isinstance(c, dict):
                kw = dict(c)
                return self.call(*kw.pop("operands", ()), **{"out": out, **kw})
            return self.call(*c, out=out)

        self.check_fit([c if isinstance(c, dict) else {"operands": c, "out": out}
                        for c in calls])
        batch = getattr(self.backend, "batch", None)
        if batch is None or self.writes:  # a writer's next call reads what it wrote
            return [one(c) for c in calls]
        with batch(procs):
            return [one(c) for c in calls]

    def _shares(self, t: CardTensor) -> bool:
        """``t`` lives in memory this session's unit can address: its own, or that of a
        session on the same device (the same bitstream on the same card; for ``golden`` and
        ``sim``: the process's host arena)."""
        mine, theirs = self.backend, t._sess.backend
        return theirs is mine or (mine.device is not None and theirs.device is mine.device)

    def _plan_key(self, given: list[Any], out: Any, params: dict[str, Any] | None = None
                  ) -> tuple[Any, ...] | None:
        """What makes two calls the same plan: the card tensors (by identity) and the
        host operands' shapes and dtypes, the per-call parameters and the output;
        ``None``: never cached."""
        if isinstance(out, str):
            return None
        def part(v: Any) -> Any:
            if isinstance(v, CardTensor):
                return id(v)
            if v is None:
                return None
            if isinstance(v, EngineTensor):
                return tuple(id(t) for t in v.tensors)
            if isinstance(v, list | tuple):
                return tuple(part(w) for w in v)
            a = v if isinstance(v, np.ndarray) else np.asarray(v)
            return (a.shape, a.dtype.str)

        parts = [part(v) for v in given]
        pk = tuple(sorted((str(k), repr(v)) for k, v in params.items())) if params else ()
        return (tuple(parts), id(out) if out is not None else None, pk)

    def _run_cached(self, entry: tuple[Any, ...], given: list[Any], cfg: dict[str, Any],
                    t0: float) -> Any:
        plan, staged = entry[0], entry[1]
        for t in [*plan.operand_tensors, *(v for ev in plan.engine_views or [] for v in ev)]:
            if t is not None and t.freed:
                raise RuntimeCallError("an operand tensor was freed")
        stage_ns = 0
        for k, j, buf, lt, n in staged:
            s0 = time.perf_counter_ns()
            v = given[k]
            if j is not None:
                v = self._engine_values(self.unit.operands[k], v)[j]
            lay.pack_into(buf.host, np.asarray(v), lt, self.beat_bytes)
            buf.sync_to_device(n)
            stage_ns += time.perf_counter_ns() - s0
        plan.cfg = cfg
        return self._finish(entry, t0, stage_ns)

    def _finish(self, entry: tuple[Any, ...], t0: float, stage_ns: int) -> Any:
        plan, _, oref, out_bytes, out_layout = entry
        otensor = oref() if oref is not None else None
        if oref is not None and (otensor is None or otensor.freed):
            raise RuntimeCallError("the out tensor was freed")
        plan.readback = self._readback_plan(plan, getattr(self, "_readback_req", None))
        self._readback_req = None
        self.last_readback: dict[str, bytes] = {}
        rec = getattr(self, "_recorder", None)
        if rec is not None and rec.capturing:  # the plan into the program (runtime/program.py)
            return rec.capture(plan, otensor)
        obuf = plan.out
        prep_s = time.perf_counter() - t0 - stage_ns / 1e9
        timing = self.backend.run(plan)
        if plan.readback:  # its own time key: neither the call's host nor its transfer time
            r0 = time.perf_counter()
            self.last_readback = self.backend.read_back(plan)
            timing["readback_s"] = time.perf_counter() - r0
        t1 = time.perf_counter()
        if otensor is None:
            obuf.sync_from_device(out_bytes)
            s0 = time.perf_counter()
            y = lay.unpack(obuf.host, plan.out_shape, plan.out_dtype, out_layout,
                           self.beat_bytes)
            unpack_s = time.perf_counter() - s0
            result: Any = y
        else:
            unpack_s = 0.0
            result = otensor
        sync_out = time.perf_counter() - t1 - unpack_s
        self.calls += 1
        self.last_plan = plan  # what the call was (call_identity: a scenario's record)
        tim = {"host_s": prep_s + unpack_s + timing.pop("host_s", 0.0)}
        if "kernel_s" in timing:
            tim["kernel_s"] = timing.pop("kernel_s")
        if self.backend.name == "card":
            tim["transfer_s"] = stage_ns / 1e9 + sync_out
        else:
            tim["host_s"] += stage_ns / 1e9 + sync_out
        tim.update(timing)
        self.last_timing = tim
        return result

    def _readback_plan(self, plan: CallPlan, req: Any
                       ) -> list[tuple[str, int, int, int, int | None]]:
        """``req`` (``Session.call``'s ``readback``) as ``(label, operand index, offset,
        bytes, engine)``, checked against the call's operands. With an engine array each
        range is read from every engine's image, labelled ``<label>@e<k>``."""
        if not req:
            return []
        names = [s["name"] for s in plan.operand_specs]
        items = ({n: (n, 0, None) for n in req} if isinstance(req, list | tuple)
                 else dict(req))
        n_eng = len(plan.engine_views) if plan.engine_views is not None else 0
        out: list[tuple[str, int, int, int, int | None]] = []
        for label, rng in items.items():
            name, off, n = (rng[0], int(rng[1]), rng[2]) if isinstance(rng, list | tuple) \
                else (str(rng), 0, None)
            if name not in names:
                raise RuntimeCallError(f"readback {label!r}: {self.unit.name} has no operand "
                                       f"{name!r} ({names})")
            k = names.index(name)
            views = ([(None, plan.operand_tensors[k])] if not n_eng else
                     [(e, plan.engine_views[e][k]) for e in range(n_eng)])  # type: ignore[index]
            for e, v in views:
                if plan.operand_specs[k]["role"] != "resident" or v is None:
                    raise RuntimeCallError(f"readback {label!r}: {name} is not a resident "
                                           "operand of this call")
                size = v.nbytes - off if n is None else int(n)
                if off < 0 or size <= 0 or off + size > v.nbytes:
                    raise RuntimeCallError(f"readback {label!r}: bytes [{off}, {off + size}) "
                                           f"outside {name} ({v.nbytes} bytes)")
                out.append((str(label) if e is None else f"{label}@e{e}", k, off, size, e))
        return out

    def counters(self) -> dict[str, Any]:
        """The last call's counters (hardware backends; slow on the card)."""
        return self.backend.counters()

    def program(self, *others: Session) -> Any:
        """Record the calls of this session (and ``others``) into a sequencer program
        instead of running them (``runtime/program.py``): ``with sess.program() as p:``."""
        from .program import Recorder

        return Recorder([self, *others])

    def soft_reset(self) -> dict[str, Any]:
        """Reset the unit without reloading the bitstream (a kernel built with
        ``asp deploy build --soft-reset``): a running call is aborted and ends, the unit's
        state is cleared, card tensors and registers stay. A kernel built without soft
        reset raises on every backend (``sim``/``fastsim`` opened without
        ``soft_reset=True`` as the card; :func:`no_soft_reset`). On ``sim`` and ``fastsim``
        with soft reset, and on ``golden`` (no kernel), there is nothing to clear (every
        simulated call starts from reset)."""
        self._check_open()
        return self.backend.reset_unit()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeCallError("session is closed")

    def close(self) -> None:
        """Free the tensors and the staging pools, then close the backend: every step runs
        even when a free raises (the first error is raised afterwards), so a failed free
        does not keep the backend, the card's lock among it, open."""
        if self._closed:
            return
        tensors, pools = list(self._tensors), list(self._pools.values())
        self._pools.clear()
        self._plans.clear()

        def closed() -> None:  # after the frees: a tensor's finalizer frees nothing then
            self._closed = True

        teardown([t.free for t in tensors] + [lambda b=b: self._free_buf(b) for b in pools]
                 + [closed, self.backend.close])

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def call_identity(plan: CallPlan) -> dict[str, Any]:
    """What makes two calls the same call, whoever made them (the host one by one, or a
    sequencer program recording the same calls): the unit, its frames and frame bytes, its
    cfg_user and the sha256 of its stream bytes (the frames as they are in memory now).
    Resident operands are not in it: they are the state a scenario carries from call to
    call, judged on their own (``bridge.scenario``)."""
    import hashlib

    sbuf, _ = plan.entries[0]
    stream = b""
    if sbuf is not None:
        sbuf.sync_from_device(plan.frames * plan.frame_bytes)
        stream = bytes(sbuf.host[:plan.frames * plan.frame_bytes])
    return {"unit": plan.unit.name, "frames": int(plan.frames),
            "frame_bytes": int(plan.frame_bytes), "cfg_user": int(plan.cfg_user),
            "stream_sha256": hashlib.sha256(stream).hexdigest()}


def unit_writes(unit: op_units.OperatorUnit) -> bool:
    """Whether ``unit`` writes its resident memory: it gives ``golden_resident``, or its
    RTL declares the slot's write port (``kernel.write_port``)."""
    if unit.golden_resident is not None:
        return True
    from agentsparse.harness.operator import kernel

    if unit.name in kernel.BUILTIN_UNITS or not unit.sources:
        return False
    try:
        return kernel.write_port(unit.name, list(unit.sources)) is not None
    except Exception:  # noqa: BLE001 - a wrong declaration is the kernel build's to report
        return False


def _mem_name(channel: int) -> str:
    from agentsparse.harness.operator import memory_plan

    return memory_plan.name_of(channel)


def _placement(p: dict[str, Any], ports: dict[str, list[int]] | None) -> dict[str, Any]:
    """The slot parameters with the default channels moved onto what the kernel's masters
    reach (``ports``: ``{"in", "res", "out": channels}`` from the backend, a kernel linked
    with ``--bind``; ``harness/operator/memory_plan.py``). A default channel the port still
    reaches is kept, so a kernel on the default binding places everything as before."""
    if not ports:
        return p
    q = dict(p)
    for key, port in (("IN_CHANNEL", "in"), ("OUT_CHANNEL", "out")):
        if q[key] not in ports[port]:
            q[key] = ports[port][0]
    res = tuple(c for c in q["RES_CHANNELS"] if c in ports["res"])
    q["RES_CHANNELS"] = res or tuple(ports["res"])
    # out="card" tensors: where the output port writes and a reading port can read
    readable = set(ports["in"]) | set(ports["res"])
    empty = tuple(c for c in (1, 3) if c in ports["out"] and c in readable)
    q["EMPTY_CHANNELS"] = empty or tuple(c for c in ports["out"] if c in readable) \
        or (q["OUT_CHANNEL"],)
    return q


WRITTEN = b"written"  # a loaded tensor changed by CardTensor.write (Session.load refuses)


def _digest(a: np.ndarray) -> bytes:
    """A hash of an array's contents (:meth:`Session.load`)."""
    import hashlib

    return hashlib.blake2b(memoryview(np.ascontiguousarray(a)).cast("B"),
                           digest_size=16).digest()


def _pool_size(nbytes: int) -> int:
    return max(4096, 1 << max(0, int(nbytes) - 1).bit_length())


LL_SAME = ("least-loaded dispatch runs a frame on any engine: every engine holds the same "
           "image (a host array, or sess.replicate), not one image per engine")


class EngineTensor:
    """One resident operand of an engine array: a card tensor per engine, engine k's on
    its pseudo-channel (``Session.replicate``, ``Session.per_engine``)."""

    def __init__(self, tensors: list[CardTensor], replicated: bool = False) -> None:
        self.tensors = list(tensors)
        self.replicated = replicated  # the same image on every engine (Session.replicate)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.tensors[0].shape

    @property
    def dtype(self) -> np.dtype:
        return self.tensors[0].dtype

    @property
    def freed(self) -> bool:
        return any(t.freed for t in self.tensors)

    def write(self, array: np.ndarray, at: int = 0) -> EngineTensor:
        for t in self.tensors:
            t.write(array, at=at)
        return self

    def free(self) -> None:
        for t in self.tensors:
            t.free()


@dataclass(frozen=True)
class ShapeOnly:
    """A host operand known by its shape and dtype alone, for :meth:`Session.check_fit`
    and :func:`plan_bytes` (a capture's operands before they are read)."""

    shape: tuple[int, ...]
    dtype: Any


_ShapeOnly = ShapeOnly
