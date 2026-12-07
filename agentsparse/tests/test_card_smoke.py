"""Card-tier smoke test: one of our operator bitstreams (opspa4 or a later one with the same
units) on the card, read and named the way every card-run record names it, and one call
through the runtime.

``card`` tier (``scripts/run_tests.py --tier card``, by hand, with the card free): never in
the ci, merge or nightly tiers. Skipped unless ``ASP_OP_XCLBIN`` names an operator
``op_krnl.xclbin`` whose ``build.json`` lists ``op_dense_small`` (the runtime's own
variable for the bitstream), and, test by test, unless the card can be read
(``xbutil examine``) and ``XILINX_XRT`` is set (``source /opt/xilinx/xrt/setup.sh`` in the
shell that starts pytest). The runtime call takes the workspace card lock itself, as
runtime sessions do: do not wrap the run in ``flock`` of the same file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.card


def _bitstream() -> Path | None:
    p = Path(os.environ.get("ASP_OP_XCLBIN", ""))
    if not p.is_file():
        return None
    try:
        units = json.loads(p.with_name("build.json").read_text()).get("units") or []
    except (OSError, json.JSONDecodeError):
        return None
    return p if "op_dense_small" in units else None


XCLBIN = _bitstream()
needs_bitstream = pytest.mark.skipif(
    XCLBIN is None, reason="ASP_OP_XCLBIN names no operator bitstream with op_dense_small "
                           "(the opspa4 link or a later one)")


@pytest.fixture(scope="module")
def card_state():
    from agentsparse.hwtools import xclbin as xb

    state = xb.card_state()
    if state.get("error") or not state.get("devices"):
        pytest.skip(f"no card readable: {state.get('error') or 'xbutil examine lists none'}")
    return state


@needs_bitstream
def test_the_bitstream_loads_on_the_card_by_interface_uuid(card_state):
    from agentsparse.hwtools import xclbin as xb

    inf = xb.info(XCLBIN)
    compat = xb.compatibility(inf, card_state)
    assert compat["loadable"], compat["why"]
    assert compat["interface_uuid"] in inf["interface_uuids"]


@needs_bitstream
def test_what_ran_is_read_alike_from_the_info_file_and_from_xclbinutil(card_state):
    """The shared identity (results.card_identity) on the real bitstream: the
    ``.xclbin.info`` v++ wrote and a fresh ``xclbinutil`` read name the same xclbin."""
    from agentsparse.bridge import engine_run
    from agentsparse.hwtools import xclbin as xb
    from agentsparse.results.card_identity import card_identity

    inf = xb.info(XCLBIN)
    compat = xb.compatibility(inf, card_state)
    fresh = card_identity(XCLBIN, info=inf, compat=compat, sha256=inf["sha256"])
    beside = card_identity(XCLBIN)
    engine = engine_run.identity("card", "op_spa", {"xclbin": str(XCLBIN)})
    keys = ("xclbin_sha256", "xclbin_uuid", "xclbin_interface_uuids", "clk_mhz",
            "requested_mhz", "bitstream_build", "bitstream_linked", "identity_verified")
    assert {k: fresh.get(k) for k in keys} == {k: beside.get(k) for k in keys} == \
        {k: engine.get(k) for k in keys}
    assert fresh["identity_verified"] == "true" and fresh["xclbin_uuid"]
    assert fresh["interface_uuid"] == compat["interface_uuid"]


@needs_bitstream
@pytest.mark.skipif(not os.environ.get("XILINX_XRT"), reason="XILINX_XRT is not set "
                    "(source /opt/xilinx/xrt/setup.sh before pytest)")
def test_one_dense_small_call_on_the_card_is_bit_exact(card_state):
    from agentsparse import runtime
    from agentsparse.harness.operator.model import dense_small as ds

    rng = np.random.default_rng(24)
    w = rng.integers(-128, 128, (32, 64), dtype=np.int8)
    b = rng.integers(-2**20, 2**20, 32).astype(np.int32)
    x = rng.integers(-128, 128, (5, 64), dtype=np.int8)
    from agentsparse.bridge import engine_run

    with runtime.open("card", "op_dense_small", params={"N_IN": 64},
                      xclbin=str(XCLBIN), lock_timeout_s=600.0) as s:
        got = s.call(x, s.load("w", w), s.to(b, name="b"))
        # read while the session holds the card: the loaded xclbin is compared
        ident = engine_run.identity("card", "op_dense_small", {"xclbin": str(XCLBIN)})
    assert np.array_equal(got, ds.dense_small(x, w, b))
    assert ident["card_xclbin_check"] == "match", ident
    assert ident["card_xclbin_uuid"] == ident["xclbin_uuid"]
    assert ident["identity_verified"] == "true", ident.get("identity_unverified")
