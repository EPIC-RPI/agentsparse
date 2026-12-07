"""Captured vectors in a cocotb testbench: ``from agentsparse.bridge.tb import replay_vectors``.

::

    from agentsparse.bridge.tb import replay_vectors

    REPLAY = replay_vectors(rows=N_OUT)   # None unless asp regress --replay / ASP_REPLAY

    @cocotb.test(skip=REPLAY is None)
    async def test_replay_capture(dut):
        w = REPLAY["weight_int"]                 # (rows, N_IN) int8, shared by all vectors
        for vec in REPLAY:                       # one dict per replayed vector
            x = vec["input_int"]                 # (N_IN,) int8
            ...                                  # drive x, compare with the golden model

The replay is decided at import time so ``skip=`` can use it. Outside a replay run the
function returns ``None`` and the testbench runs as before. A capture whose width does not
match the point's parameters is an error raised here, not a silent truncation: pass
``n_in`` to have it checked.
"""

from __future__ import annotations

from typing import Any

from .errors import BridgeError
from .replay import Replay, open_replay, request


def replay_vectors(*, rows: int | None = None, n_in: int | None = None,
                   **kw: Any) -> Replay | None:
    """The replay requested by the driver, quantized and sub-sampled, restricted to the
    first ``rows`` weight rows; ``None`` when no replay is requested."""
    if request() is None:
        return None
    rp = open_replay(rows=rows, **kw)
    if n_in is not None and rp.capture.n_in != n_in:
        raise BridgeError(f"capture {rp.name} has {rp.capture.n_in} input features but the "
                          f"point has {n_in}; run the point with --set N_IN={rp.capture.n_in} "
                          "or slice the capture (asp bridge slice)")
    return rp
