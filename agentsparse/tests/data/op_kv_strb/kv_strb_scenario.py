"""One scenario of the write-port test unit ``op_kv_strb`` that any backend runs alike
(``tests/test_card_write_port.py`` on the card, ``tests/test_operator_writes_persist.py``
on fastsim): what the unit wrote is read back exactly (whole tensor and an unaligned
sub-range), the next call reads it, and a host write of other rows of the same page
(``CardTensor.write(at=)``) leaves the unit's bytes alone."""

from __future__ import annotations

from typing import Any

import numpy as np
from kv_strb_model import BB, frame, golden, golden_resident, run

N_BEATS = 256  # 8 KiB: two 4 KiB pages


def unit(name: str = "op_kv_strb", sources: list[Any] | None = None) -> Any:
    from agentsparse.harness.operator import units

    sig = {"unit": name, "golden": "kv_strb_model:golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", 2 * BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    u = units.OperatorUnit(name=name, signature=sig, golden=golden, param_defaults={},
                           cfg_user=lambda up, sp, present: 0, sources=list(sources or []),
                           golden_resident=golden_resident)
    units.register(u)
    return u


def run_scenario(sess: Any, seed: int = 5) -> dict[str, Any]:
    """Run it on an open session of ``op_kv_strb``; returns what was checked (each check
    an assertion)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, N_BEATS * BB, dtype=np.uint8)
    # appends: beat 130 whole, beat 131 masked (one token's bytes), beat 7 whole
    w = np.stack([
        frame(0, 130, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes()),
        frame(0, 131, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes(),
              strb=0x0FF0F00F),
        frame(0, 7, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes())])
    after = run(w, img)[1]
    t = sess.to(img, name="img")
    y = sess.call(w, t)
    assert np.array_equal(y, golden(w, img)), "the appends' output beats"
    # before anything reads the tensor back (its host view still the image before the
    # call, on the card): a host write into other bytes of the page the unit wrote
    rows = rng.integers(0, 256, 2 * BB, dtype=np.uint8)
    t.write(rows, at=128 * BB)  # beats 128..129, beside the unit's 130..131 in page 1
    want = after.copy()
    want[128 * BB:130 * BB] = rows
    # the next call (reads only) sees the unit's writes and the host's; read back after it
    r = np.stack([frame(1, 128, 4), frame(1, 7, 1)])
    rb = {"all": ("img", 0, img.size), "odd": ("img", 130 * BB + 3, 2 * BB - 7)}
    z = sess.call(r, t, readback=rb)
    got = dict(sess.last_readback)
    assert np.array_equal(z, run(r, want)[0]), "the next call reads the writes"
    assert got["all"] == want.tobytes(), "whole-image read-back"
    assert got["odd"] == want[130 * BB + 3:132 * BB - 4].tobytes(), "unaligned sub-range"
    assert np.array_equal(t.cpu(), want), "the tensor holds the writes (page-rounded sync)"
    return {"bytes_checked": len(got["all"]) + len(got["odd"]), "after": want}
