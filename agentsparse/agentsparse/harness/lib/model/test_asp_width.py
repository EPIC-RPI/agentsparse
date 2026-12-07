"""Tests of model/asp_width.py."""

import pytest

from agentsparse.harness.lib.model.asp_width import adapt


def test_adapt_packs_with_zero_fill_serialises_and_wires():
    w = [bytes([k]) * 4 for k in range(3)]
    assert adapt(w, [False, False, True], 4, 8) == ([w[0] + w[1], w[2] + bytes(4)],
                                                    [False, True])
    assert adapt([b"abcdefgh"], [True], 8, 4) == ([b"abcd", b"efgh"], [False, True])
    assert adapt(w, [False, False, True], 4, 4) == (w, [False, False, True])
    with pytest.raises(ValueError):
        adapt(w[:1], [False], 4, 8)  # a stream that stops inside an output word
