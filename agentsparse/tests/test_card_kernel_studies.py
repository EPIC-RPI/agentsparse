"""Card-tier test of a kernel holding units of two studies (``runtime.open_kernel("card",
...)``, ``runtime/multi.py``): one card tensor written by study W's unit (``op_kv_strb``,
the write-port test unit) and read by study R's (``rdr``, a plain reader), both sessions on
the process's one opened card, its one lock and its memory
(``tests/test_operator_kernel_studies.py`` runs the same on golden, fastsim and cocotb).

NEVER RUN: no bitstream holds two studies' units. ``card`` tier (``scripts/run_tests.py
--tier card``, by hand, the card free). Skipped unless ``ASP_MU_XCLBIN`` names an operator
``op_krnl.xclbin`` whose ``build.json`` lists ``op_kv_strb`` and ``rdr`` and ``XILINX_XRT``
is set. The sessions take the workspace card lock themselves (no outer ``flock``). The
bitstream (one link, about 1.5 to 2 h), from the two throwaway studies, W driving:

    python -c "import sys; from pathlib import Path; sys.path.insert(0, 'tests'); \\
        import test_operator_kernel_studies as t; t.make_pair(Path('<dir>'))"
    asp -C <dir>/w deploy build --build-dir <dir>/build      # [harness.kernel] w + r
    ASP_MU_XCLBIN=<dir>/build/op_krnl.xclbin python scripts/run_tests.py --tier card \\
        --files tests/test_card_kernel_studies.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.card

sys.path.insert(0, str(Path(__file__).parent))


def _bitstream() -> Path | None:
    p = Path(os.environ.get("ASP_MU_XCLBIN", ""))
    if not p.is_file():
        return None
    try:
        b = json.loads(p.with_name("build.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return p if {"op_kv_strb", "rdr"} <= set(b.get("units") or []) else None


XCLBIN = _bitstream()


@pytest.mark.skipif(XCLBIN is None, reason="ASP_MU_XCLBIN names no operator bitstream with "
                                           "op_kv_strb and rdr (none linked yet)")
@pytest.mark.skipif(not os.environ.get("XILINX_XRT"), reason="XILINX_XRT is not set "
                    "(source /opt/xilinx/xrt/setup.sh before pytest)")
def test_two_studies_units_share_one_card_tensor():
    import test_operator_kernel_studies as t

    from agentsparse import runtime

    c = t._calls()
    with runtime.open_kernel("card", ["op_kv_strb", "rdr"], xclbin=str(XCLBIN)) as k:
        assert {"op_kv_strb", "rdr"} <= set(k.units)
        img = k.to(c["img"], name="kv")
        k.call("op_kv_strb", c["w"], img.view((t.N_BEATS, t.BB)))
        z = k.call("rdr", c["probe"], img)
        assert np.array_equal(img.cpu(), c["after"]), "the writer's bytes in card memory"
        assert np.array_equal(z, c["want"]), "the reader of the other study reads them"
        assert k["rdr"].backend.card is k["op_kv_strb"].backend.card  # one opened card
