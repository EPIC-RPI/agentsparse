"""Operator runtime: a dataflow accelerator unit in a torch model's forward pass.

One operator definition, four interchangeable backends with the same call and the same
integer results, bit for bit (docs/contracts/harness.md, "operator")::

    from agentsparse import runtime
    sess = runtime.open(backend="golden" | "sim" | "fastsim" | "card", unit="op_dense_small",
                        params={"N_IN": 64}, **backend_options)   # once per process
    w = sess.to(w_int, name="layer0.w", layout="w")   # host -> card tensor (or sess.load)
    y = sess.call(x_int, w)                           # host stream in, host array out
    t = sess.call(x_int, w, out="card")               # result stays on the card
    sess.last_timing                                  # host_s / transfer_s / kernel_s
    sess.counters()                                   # hardware backends: last call
    ys = sess.call_many([(x0, w), (x1, w)])           # independent calls (fastsim: N procs)
    sess.close()

Every operand is a card tensor (``sess.to``) or a host array (moved through a pooled,
reused buffer). Each unit ships an operand signature (``agentsparse.harness.operator.
units``) that ``call`` checks: roles ``stream`` (the input stream), ``resident`` (read
through the unit's request port), ``out``. ``sess.call(x, resident=h)`` is the
one-stream one-resident shorthand.

Backends: ``golden`` (the unit's golden function), ``sim`` (the unit's RTL in the
operator kernel under cocotb + Verilator against the calibrated HBM model;
``sample_frames``), ``fastsim`` (the same kernel and memory model with a compiled C++
testbench: the same cycles and counters as ``sim`` wherever the two are compared (the
configurations ``runtime/fastsim.py`` lists), about 100 (monitors off in both) to
170-290 (on in both) times faster; ``checked``, ``procs``), ``card`` (the bitstream on
the U280; needs ``XILINX_XRT``; holds the card lock). The card backend is for bit-exact
function at model scale and real-traffic counters: its wall-clock is not a speed-up
claim.

Several units in one kernel, one memory, each unit called by name (a writer and a reader
of one image, from two studies): ``runtime.open_kernel(backend, units, params)``
(``runtime/multi.py``).

Known limits:

- A card call that times out on a bitstream without soft reset makes the card unusable
  for the process (``runtime/card.py``); reopening the same bitstream does not reset the
  kernel (XRT skips loading the xclbin it holds): load another bitstream first and then
  this one, or reset the card.
- ``runtime/program.py`` (sequencer programs, frozen) never checks the card's unusable
  mark: a program run after such a timeout is not refused.
- 512-bit sequencer runs on fastsim read 32-byte beats (``fastsim/program.py``, frozen
  path, not fixed); a 512-bit slot's memory timing is the 256-bit preset's (uncalibrated).
- fastsim has no poll limit by default where ``sim`` stops at 400,000 polls: a call the
  ``sim`` backend gives up on may pass on fastsim (``max_cycles=`` bounds it).
"""

from __future__ import annotations

import os
from typing import Any

from agentsparse.harness.operator import units as op_units

from .session import CardTensor, RuntimeCallError, Session

BACKENDS = ("golden", "sim", "fastsim", "card")


def open(backend: str = "golden", unit: str = "op_dense_small",  # noqa: A001
         params: dict[str, Any] | None = None, slot: dict[str, Any] | None = None,
         **backend_options: Any) -> Session:
    """A session of ``unit`` with ``params`` on ``backend``. ``slot`` overrides the
    operator harness's parameters (they must match the bitstream for ``card``)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r}: one of {BACKENDS}")
    xclbin = None
    if backend == "card":  # the bitstream the card backend opens: xclbin=, else the variable
        from .card import XCLBIN_ENV

        xclbin = backend_options.get("xclbin") or os.environ.get(XCLBIN_ENV) or None
    u = op_units.get(unit, xclbin=xclbin) if isinstance(unit, str) else unit
    if backend == "golden":
        from .golden import GoldenBackend

        be: Any = GoldenBackend(u, **backend_options)
    elif backend == "sim":
        from .sim import SimBackend

        be = SimBackend(u, slot_overrides=slot, **backend_options)
    elif backend == "fastsim":
        from .fastsim import FastsimBackend

        be = FastsimBackend(u, slot_overrides=slot, **backend_options)
    else:
        from .card import CardBackend

        be = CardBackend(u, slot_overrides=slot, unit_params=u.params(params),
                         **backend_options)
    try:
        return Session(be, u, params or {}, slot)
    except Exception:
        be.close()
        raise


def open_kernel(backend: str, units: list[Any], params: dict[str, Any] | None = None,
                slot: dict[str, Any] | None = None, **backend_options: Any) -> Any:
    """A session over one kernel holding ``units`` (``runtime/multi.py``)."""
    from .multi import open_kernel as _open

    return _open(backend, units, params, slot, **backend_options)


def unit_info(unit: str, xclbin: str | None = None) -> dict[str, Any]:
    """What a caller needs before ``open``: the unit's operand signature, its accepted
    parameters with their defaults (``open(params=)`` rejects any other name) and the
    import path of its golden function. ``unit`` may be a study's unit,
    ``"<study dir>::<unit>"``, or one a bitstream records (``xclbin``)."""
    u = op_units.get(unit, xclbin=xclbin)
    return {"unit": u.name, "signature": u.signature, "params": dict(u.param_defaults),
            "golden": u.signature.get("golden"),
            "cfg_keys": sorted(set(u.signature.get("cfg_keys", ())) | {"timeout_s"}),
            **({"study": str(u.root), "per_call": list(u.per_call), **u.info}
               if u.root is not None else {})}


__all__ = ["BACKENDS", "CardTensor", "RuntimeCallError", "Session", "open", "open_kernel",
           "unit_info"]
