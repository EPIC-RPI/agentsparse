"""Card-tier test of the write port's memory on the card: a unit that writes its resident
memory (``op_kv_strb``, ``tests/data/op_kv_strb``), its writes read back through the
runtime (``Session.call(readback=...)``: ``Backend.read_back``, one exact-range
``xrtBOSync`` from the device per range, an unaligned one included), the tensor read whole
(``CardTensor.cpu``, a page-rounded sync), the next call reading what the unit wrote, and a
host partial write (``CardTensor.write(at=)``, an exact-range sync to the device) into the
page the unit wrote, made while the host's view of that page is stale, leaving the unit's
bytes alone (``tests/data/op_kv_strb/kv_strb_scenario.py``; the same scenario runs on
fastsim in ``tests/test_operator_writes_persist.py``).

NEVER RUN YET: no bitstream holds a writing unit. ``card`` tier (``scripts/run_tests.py
--tier card``, by hand, the card free). Skipped unless ``ASP_WR_XCLBIN`` names an operator
``op_krnl.xclbin`` whose ``build.json`` lists ``op_kv_strb``, the card can be read and
``XILINX_XRT`` is set. The session takes the workspace card lock itself (no outer
``flock``). The bitstream (one link, about 1.5 to 2 h), from the throwaway operator study
whose unit is ``op_kv_strb`` (``tests/test_operator_write_port.py::_writer_study``):

    python -c "import sys; from pathlib import Path; sys.path.insert(0, 'tests'); \\
        import test_operator_write_port as t; t._writer_study(Path('<dir>'))"
    asp -C <dir>/wstudy deploy build --build-dir <dir>/build
    ASP_WR_XCLBIN=<dir>/build/op_krnl.xclbin python scripts/run_tests.py --tier card \\
        --files tests/test_card_write_port.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.card

DATA = Path(__file__).parent / "data" / "op_kv_strb"
sys.path.insert(0, str(DATA))


def _bitstream() -> Path | None:
    p = Path(os.environ.get("ASP_WR_XCLBIN", ""))
    if not p.is_file():
        return None
    try:
        units = json.loads(p.with_name("build.json").read_text()).get("units") or []
    except (OSError, json.JSONDecodeError):
        return None
    return p if "op_kv_strb" in units else None


XCLBIN = _bitstream()


@pytest.mark.skipif(XCLBIN is None, reason="ASP_WR_XCLBIN names no operator bitstream with "
                                           "op_kv_strb (none linked yet)")
@pytest.mark.skipif(not os.environ.get("XILINX_XRT"), reason="XILINX_XRT is not set "
                    "(source /opt/xilinx/xrt/setup.sh before pytest)")
def test_the_units_writes_on_the_card_are_read_back_and_kept():
    from agentsparse import runtime
    from agentsparse.hwtools import xclbin as xb

    state = xb.card_state()
    if state.get("error") or not state.get("devices"):
        pytest.skip(f"no card readable: {state.get('error') or 'xbutil examine lists none'}")
    import kv_strb_scenario as sc

    u = sc.unit(sources=[DATA / "op_kv_strb.sv"])
    with runtime.open("card", u, xclbin=str(XCLBIN), lock_timeout_s=600.0) as sess:
        out = sc.run_scenario(sess)
    assert out["bytes_checked"] == sc.N_BEATS * sc.BB + 2 * sc.BB - 7
