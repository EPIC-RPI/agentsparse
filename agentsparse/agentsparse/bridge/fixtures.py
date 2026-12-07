"""Pytest fixture ``replay`` for golden-model tests.

Make it visible to the tests under ``model/`` with one line in ``model/conftest.py``::

    from agentsparse.bridge.fixtures import replay  # noqa: F401

A test that takes ``replay`` runs on the captured, quantized vectors of a replay run
(``asp regress --replay PATH``) and is skipped otherwise::

    def test_golden_on_capture(replay):
        w = replay["weight_int"][:N_OUT]
        for vec in replay:
            y, sel, _ = topk_matvec(vec["input_int"], w)
"""

from __future__ import annotations

import pytest

from .replay import Replay, open_replay, request


@pytest.fixture(scope="session")
def replay() -> Replay:
    if request() is None:
        pytest.skip("no capture replayed (asp regress --replay PATH, or ASP_REPLAY)")
    return open_replay()
