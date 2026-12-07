"""A loopback fake of the operator runtime (``agentsparse.runtime``), for tests and dry runs.

It has the runtime's API (operator interface spec, section 2 and addenda v0.2, v0.3)::

    sess = loopback.open(backend="card", unit="module:function", params={...}, **options)
    t = sess.to(array, name=None, layout=None, channel=None)   # host -> "card": CardTensor
    t.cpu(), t.numpy(), t.free(), t.shape, t.dtype, t.nbytes, t.layout, t.address, ...
    e = sess.empty(shape, dtype, name=None, channel=None)      # an output tensor
    y = sess.call(*operands, out=None, cfg={})   # operands: CardTensor or host ndarray
    h = sess.load("weights/<name>", w)           # sugar: sess.to(w, name, layout=<unit's>)
    y = sess.call(x, resident=h, cfg={})         # sugar: one stream, one resident operand
    sess.operands                                # the unit's operand signature
    sess.last_timing                             # {"host_s", "kernel_s"} of the last call
    sess.counters()                              # the last call's counters
    sess.close()

and enforces the discipline a hardware backend needs: every operand is checked against the
unit's **operand signature** (role, dtype, shape rule, layout; a mismatch raises), a card
tensor is used only by its own session and never after ``free``/``close``, named tensors
are idempotent (same name and data: same handle; other data: an error), unknown ``cfg``
keys are refused, frames are integer and C-contiguous. It computes in-process with the
unit's golden function, ``function(*operand_arrays, **params)`` (``compute="numpy"``, the
reference) or ``function_torch`` on ``device`` (``compute="torch"``). Whatever ``backend``
it is asked to be, it is not hardware: ``tier`` is ``"model"`` and ``fake`` is true, so a
record written from it can never claim simulation or card evidence.

**Operand signatures.** A list of ``{"name", "role", "dtype", "shape", "layout"}``:
``role`` is ``stream`` (exactly one, first), ``resident`` (any number) or ``out`` (exactly
one, last); ``dtype`` a NumPy dtype name or a ``|``-separated choice; ``shape`` a list of
symbols bound consistently across the operands (the out shape is derived from them);
``layout`` the layout a resident operand must have been moved with; ``optional`` (trailing
operands only) may be left out of a call. A shape entry is an integer, a parameter name
(resolved through ``<function>_params(**params)`` when the module defines it, which also
derives widths from the parameters), a free symbol bound by the operands, or a product
with one free factor (``"16*n_blk"``). The golden
module may declare ``<function>_operands``; otherwise the unit is a matrix-vector unit
(``MATVEC``: ``x`` stream ``[frames, n_in]``, ``w`` resident ``[n_out, n_in]`` layout
``column``, out ``[frames, n_out]``). ``attend`` below is a test operator with two
resident operands (``ATTEND``: query stream, keys and values resident).

``fault`` injects one failure so every error path of a real backend can be exercised::

    {"kind": "wrong_row", "call": 3, "row": 0, "col": 5}   # y[row, col] += 1 on call 3
    {"kind": "short", "call": 0}                           # one frame fewer than sent
    {"kind": "timeout", "call": 1}                         # TimeoutError, as a stuck kernel
    {"kind": "float", "call": 0}                           # a float result

``call`` counts from 0 over the session (every layer's calls); ``"call": "every"`` faults
every call.
"""

from __future__ import annotations

import importlib
import time
from typing import Any

import numpy as np

FAULTS = ("wrong_row", "short", "timeout", "float")
SIMULATING = ("sim", "fastsim")  #: backends whose counters name the frames simulated
COMPUTE = ("numpy", "torch")
ROLES = ("stream", "resident", "out")
ALIGN = 4096

MATVEC: list[dict[str, Any]] = [
    {"name": "x", "role": "stream", "dtype": "int8|int16", "shape": ["frames", "n_in"]},
    {"name": "w", "role": "resident", "dtype": "int8|int16", "shape": ["n_out", "n_in"],
     "layout": "column"},
    {"name": "out", "role": "out", "dtype": "int64", "shape": ["frames", "n_out"]},
]


# ------------------------------------------------------------------ the test operator
def attend(q, keys, values, SHIFT: int = 0):  # noqa: N803
    """Integer attention-shaped operator (no softmax): ``((q @ keys.T) @ values) >> SHIFT``.

    ``q`` (frames, d) streams in; ``keys`` (n, d) and ``values`` (n, d_v) are resident.
    Exact in int64 for int8 operands while ``n * d * 127**3 < 2**63``."""
    q, k, v = (np.asarray(a, dtype=np.int64) for a in (q, keys, values))
    return ((q @ k.T) @ v) >> SHIFT


attend_operands: list[dict[str, Any]] = [
    {"name": "q", "role": "stream", "dtype": "int8", "shape": ["frames", "d"]},
    {"name": "keys", "role": "resident", "dtype": "int8", "shape": ["n", "d"], "layout": "row"},
    {"name": "values", "role": "resident", "dtype": "int8", "shape": ["n", "d_v"],
     "layout": "row"},
    {"name": "out", "role": "out", "dtype": "int64", "shape": ["frames", "d_v"]},
]
ATTEND = "torch_model_injector.loopback:attend"


def check_signature(sig: list[dict[str, Any]], where: str = "operand signature") -> None:
    """One stream operand first, residents, one out operand last; every entry complete."""
    roles = [o.get("role") for o in sig]
    if (len(sig) < 2 or roles[0] != "stream" or roles[-1] != "out"
            or any(r != "resident" for r in roles[1:-1])):
        raise ValueError(f"{where}: roles must be stream, resident..., out; got {roles}")
    for o in sig:
        if not {"name", "role", "dtype", "shape"} <= set(o):
            raise ValueError(f"{where}: operand {o} lacks name, role, dtype or shape")


class CardTensor:
    """A tensor held by the (fake) card: what ``to``, ``empty`` and ``call(out=...)``
    return. ``cpu()``/``numpy()`` copy it back exactly; ``free()`` releases it."""

    def __init__(
        self,
        session: LoopbackSession,
        data: np.ndarray,
        *,
        name: str | None,
        layout: str,
        channel: int,
        address: int,
    ) -> None:
        self._session = session
        self._data: np.ndarray | None = data
        self.name = name
        self.layout = layout
        self.channel = channel
        self.address = address
        self.shape = tuple(int(d) for d in data.shape)
        self.dtype = data.dtype
        self.nbytes = int(data.nbytes)

    @property
    def freed(self) -> bool:
        return self._data is None

    def _array(self) -> np.ndarray:
        self._session._open()
        if self._data is None:
            raise RuntimeError(f"loopback: card tensor {self.name or hex(self.address)} was freed")
        return self._data

    def cpu(self) -> np.ndarray:
        return self._array().copy()

    numpy = cpu

    def free(self) -> None:
        if self._data is not None:
            self._session._release(self)
            self._data = None

    def __repr__(self) -> str:  # pragma: no cover
        return (f"CardTensor({self.name!r}, shape={self.shape}, dtype={self.dtype}, "
                f"layout={self.layout}, channel={self.channel}, address={self.address:#x})")


class LoopbackSession:
    """One fake runtime session (``open``)."""

    tier = "model"
    fake = True

    def __init__(
        self,
        backend: str,
        unit: str,
        params: dict[str, Any] | None,
        *,
        compute: str = "numpy",
        device: str = "cpu",
        fault: dict[str, Any] | None = None,
        cfg_keys: tuple[str, ...] | list[str] = (),
        channels: int = 4,
        lock: bool | None = None,
        sample_frames: int | None = None,
    ) -> None:
        from .unit import load_unit

        if compute not in COMPUTE:
            raise ValueError(f"loopback: compute {compute!r}, one of {COMPUTE}")
        if fault is not None and fault.get("kind") not in FAULTS:
            raise ValueError(f"loopback: fault kind {fault.get('kind')!r}, one of {FAULTS}")
        self.backend = backend
        self.unit = unit
        self.params = dict(params or {})
        self.compute = compute
        self.device = device
        self.fault = dict(fault) if fault else None
        self.cfg_keys = set(cfg_keys)
        self.channels = channels
        self.lock = lock
        #: posing as ``sim``/``fastsim``: the frames "simulated" per call (the runtime's
        #: ``sample_frames``; the others are the golden model's, as the real runtime's are)
        self.sample_frames = sample_frames
        self.fn, self.fast, _ = load_unit(unit, [])
        if compute == "torch" and self.fast is None:
            raise ValueError(f"loopback: compute='torch' but {unit} has no fast path")
        mod, _, fn = unit.partition(":")
        module = importlib.import_module(mod)
        sig = getattr(module, f"{fn}_operands", None) or MATVEC
        check_signature(sig, f"loopback: {unit} operand signature")
        self.operands: list[dict[str, Any]] = [dict(o) for o in sig]
        # Shape symbols that name parameters: the unit's ``<function>_params(**params)``
        # (all parameters with the derived ones) when it has one, else the parameters.
        derive = getattr(module, f"{fn}_params", None)
        self.shape_params: dict[str, Any] = (
            dict(derive(**self.params)) if callable(derive) else dict(self.params))
        self.closed = False
        self.calls = 0
        self.loads = 0
        self.host_moves = 0
        self.resident_bytes = 0
        self.last_timing: dict[str, float] = {}
        self._last_counters: dict[str, int] = {}
        self._tensors: list[CardTensor] = []
        self._named: dict[str, CardTensor] = {}
        self._next_address = 0
        self._next_channel = 0
        self._dev: dict[int, Any] = {}

    # ------------------------------------------------------------------ memory
    def _open(self) -> None:
        if self.closed:
            raise RuntimeError("loopback: session is closed")

    def _place(self, data: np.ndarray, name: str | None, layout: str, channel: int | None
               ) -> CardTensor:
        if channel is None:
            channel = self._next_channel % self.channels
            self._next_channel += 1
        elif not 0 <= channel < self.channels:
            raise ValueError(f"loopback: channel {channel} outside 0..{self.channels - 1}")
        t = CardTensor(self, data, name=name, layout=layout, channel=channel,
                       address=self._next_address)
        self._next_address += -(-max(1, data.nbytes) // ALIGN) * ALIGN
        self._tensors.append(t)
        if name is not None:
            self._named[name] = t
        self.resident_bytes += data.nbytes
        return t

    def _release(self, t: CardTensor) -> None:
        self.resident_bytes -= t.nbytes
        self._dev.pop(id(t), None)
        if t.name is not None and self._named.get(t.name) is t:
            del self._named[t.name]

    def to(
        self,
        array: np.ndarray,
        name: str | None = None,
        layout: str | None = None,
        channel: int | None = None,
    ) -> CardTensor:
        """Move ``array`` to the card. A named tensor is idempotent: the same name with
        equal data returns the same handle, with other data is an error."""
        self._open()
        if not isinstance(array, np.ndarray):
            raise TypeError(f"loopback: to() takes an ndarray, got {type(array).__name__}")
        if name is not None:
            held = self._named.get(name)
            if held is not None:
                same = (held.shape == array.shape and held.dtype == array.dtype
                        and np.array_equal(held._array(), array))
                if same and (layout is None or layout == held.layout):
                    return held
                raise ValueError(f"loopback: {name} is already on the card with other data")
        self.loads += 1
        return self._place(np.ascontiguousarray(array).copy(), name, layout or "row", channel)

    def empty(
        self, shape: tuple[int, ...] | list[int], dtype: Any, name: str | None = None,
        channel: int | None = None,
    ) -> CardTensor:
        self._open()
        return self._place(np.zeros(tuple(shape), dtype=np.dtype(dtype)), name, "row", channel)

    def load(self, name: str, array: np.ndarray) -> CardTensor:
        """Sugar: ``to(array, name, layout=<the unit's first resident operand's>)``."""
        if not isinstance(name, str) or not name:
            raise ValueError("loopback: resident name must be a non-empty string")
        _int_array(array, "resident array")
        res = [o for o in self.operands if o["role"] == "resident"]
        return self.to(array, name=name, layout=res[0].get("layout") if res else None)

    # ------------------------------------------------------------------ calls
    def call(
        self,
        *operands: Any,
        out: CardTensor | str | None = None,
        cfg: dict[str, Any] | None = None,
        resident: CardTensor | None = None,
    ) -> np.ndarray | CardTensor:
        self._open()
        if resident is not None:  # sugar: call(x, resident=h)
            operands = (*operands, resident)
        cfg = {} if cfg is None else cfg
        if not isinstance(cfg, dict) or set(cfg) - self.cfg_keys:
            raise ValueError(f"loopback: unknown cfg keys {sorted(set(cfg) - self.cfg_keys)}")
        t0 = time.perf_counter()
        arrays, shape_out = self._bind(operands, out)
        n = self.calls
        self.calls += 1
        fault = self.fault if self.fault and self.fault.get("call", 0) in (n, "every") else None
        if fault and fault["kind"] == "timeout":
            raise TimeoutError(f"loopback: kernel did not finish (injected, call {n})")
        t1 = time.perf_counter()
        y = self._compute(arrays, operands)
        t2 = time.perf_counter()
        if y.shape != shape_out:
            raise RuntimeError(f"loopback: {self.unit} returned {y.shape}, signature says "
                               f"{shape_out}")
        if fault and fault["kind"] == "wrong_row":
            y = y.copy()
            y[fault.get("row", 0), fault.get("col", 0)] += 1
        elif fault and fault["kind"] == "short":
            y = y[:-1]
        elif fault and fault["kind"] == "float":
            y = y.astype(np.float64)
        result: np.ndarray | CardTensor = y
        if isinstance(out, CardTensor):
            dst = out._array()
            if dst.shape != y.shape or not np.can_cast(y.dtype, dst.dtype, "same_kind"):
                raise ValueError(f"loopback: out tensor {dst.shape} {dst.dtype} cannot hold "
                                 f"{y.shape} {y.dtype}")
            dst[...] = y
            result = out
        elif out == "card":
            result = self._place(np.ascontiguousarray(y), None, "row", None)
        t3 = time.perf_counter()
        self.last_timing = {"host_s": (t1 - t0) + (t3 - t2), "kernel_s": t2 - t1}
        self._last_counters = {
            "frames": int(arrays[0].shape[0]),
            "bytes_in": int(arrays[0].nbytes),
            "bytes_out": int(y.nbytes),
            "resident_bytes_read": int(sum(a.nbytes for a in arrays[1:])),
        }
        if self.backend in SIMULATING:  # the simulation runtimes name what they simulated
            nf = int(arrays[0].shape[0])
            self._last_counters["frames_simulated"] = list(  # type: ignore[assignment]
                range(nf if self.sample_frames is None else min(nf, self.sample_frames)))
        return result

    def _bind(self, operands: tuple[Any, ...], out: Any) -> tuple[list[np.ndarray], tuple]:
        """Check the operands against the signature; returns their arrays and the out shape."""
        ins = self.operands[:-1]
        need = len([o for o in ins if not o.get("optional")])
        if not need <= len(operands) <= len(ins):
            names = ", ".join(f"{o['name']} ({o['role']})" for o in ins)
            count = f"{need}" if need == len(ins) else f"{need}..{len(ins)}"
            raise TypeError(f"loopback: {self.unit} takes {count} operands ({names}), "
                            f"got {len(operands)}")
        sym: dict[str, int] = {}
        arrays = []
        for spec, op in zip(ins[:len(operands)], operands, strict=True):
            where = f"loopback: operand {spec['name']} ({spec['role']})"
            if isinstance(op, CardTensor):
                if op._session is not self:
                    raise ValueError(f"{where}: a card tensor of another session")
                a = op._array()
                want = spec.get("layout")
                if spec["role"] == "resident" and want and op.layout != want:
                    raise ValueError(f"{where}: layout {op.layout!r}, the unit needs {want!r}")
            elif isinstance(op, np.ndarray):
                a = _int_array(op, spec["name"]) if spec["role"] == "stream" else op
                self.host_moves += 1  # through the pooled buffer
            else:
                raise TypeError(f"{where}: a CardTensor or ndarray, got {type(op).__name__}")
            if a.dtype.name not in spec["dtype"].split("|"):
                raise TypeError(f"{where}: dtype {a.dtype}, the unit takes {spec['dtype']}")
            if a.ndim != len(spec["shape"]):
                raise ValueError(f"{where}: shape {a.shape}, the unit takes {spec['shape']}")
            for s, d in zip(spec["shape"], a.shape, strict=True):
                s, d = self._factor(s, int(d), sym, where)
                fixed = s if isinstance(s, int) else self.shape_params.get(s)
                if fixed is not None and int(fixed) != d:
                    raise ValueError(f"{where}: {s} is {fixed} for this unit, got {d}")
                if sym.setdefault(str(s), int(d)) != d:
                    raise ValueError(f"{where}: {s}={d}, another operand has {s}={sym[s]}")
            arrays.append(a)
        shape_out = tuple(
            int(s) if isinstance(s, int) else int(sym[s]) if s in sym
            else int(self.shape_params[s]) for s in self.operands[-1]["shape"])
        if out is not None and not isinstance(out, CardTensor) and out != "card":
            raise TypeError("loopback: out is None, 'card' or a CardTensor")
        return arrays, shape_out

    def _factor(self, s: Any, d: int, sym: dict[str, int], where: str) -> tuple[Any, int]:
        """A product entry (``"16*n_blk"``): the known factors (integers, parameters, bound
        symbols) divide ``d`` and leave the one free factor; returns ``(free, d / known)``
        (or the entry itself when it is not a product)."""
        if not isinstance(s, str) or "*" not in s:
            return s, d
        known, free = 1, []
        for f in (x.strip() for x in s.split("*")):
            if f.lstrip("-").isdigit():
                known *= int(f)
            elif f in self.shape_params:
                known *= int(self.shape_params[f])
            elif f in sym:
                known *= sym[f]
            else:
                free.append(f)
        if len(free) > 1:
            raise ValueError(f"{where}: shape entry {s!r} has more than one free factor")
        if known == 0 or d % known:
            raise ValueError(f"{where}: {d} is not a multiple of {known} ({s})")
        return (free[0], d // known) if free else (d // known * known, d)

    def _compute(self, arrays: list[np.ndarray], operands: tuple[Any, ...]) -> np.ndarray:
        if self.compute == "numpy":
            res = self.fn(*(a.astype(np.int64) for a in arrays), **self.params)
            return np.asarray(res["out"] if isinstance(res, dict) else res).astype(np.int64)
        import torch

        dev = torch.device(self.device)
        ts = []
        for a, op in zip(arrays, operands, strict=True):
            if isinstance(op, CardTensor):  # resident copies stay on the device
                if id(op) not in self._dev:
                    self._dev[id(op)] = torch.from_numpy(a.astype(np.int64)).to(dev)
                ts.append(self._dev[id(op)])
            else:
                ts.append(torch.from_numpy(a.astype(np.int64)).to(dev))
        res = self.fast(*ts, **self.params)
        o = res["out"] if isinstance(res, dict) else res
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return o.cpu().numpy().astype(np.int64)

    def counters(self) -> dict[str, int]:
        self._open()
        return dict(self._last_counters)

    def close(self) -> None:
        for t in list(self._tensors):
            t.free()
        self._tensors.clear()
        self.closed = True


def _int_array(a: Any, what: str) -> np.ndarray:
    if not isinstance(a, np.ndarray) or not np.issubdtype(a.dtype, np.integer):
        got = type(a).__name__ + (f" of {a.dtype}" if isinstance(a, np.ndarray) else "")
        raise TypeError(f"loopback: {what} must be an integer ndarray, got {got}")
    if not a.flags.c_contiguous:
        raise ValueError(f"loopback: {what} must be C-contiguous")
    return a


def open(  # noqa: A001 - the runtime's name
    backend: str = "golden",
    unit: str = "",
    params: dict[str, Any] | None = None,
    **options: Any,
) -> LoopbackSession:
    """A fake session with the runtime's ``open`` signature (see the module docstring)."""
    return LoopbackSession(backend, unit, params, **options)


__all__ = [
    "ATTEND",
    "FAULTS",
    "MATVEC",
    "CardTensor",
    "LoopbackSession",
    "attend",
    "check_signature",
    "open",
]
