"""Agreement between the golden model and the policy on a captured tensor (bridge contract).

From the package template (agentsparse/bridge/data/check_agreement.py). ``asp regress`` runs it after the golden tests with the capture named by ``--replay`` (or
``ASP_REPLAY``) in the environment; without a capture, or with a capture that holds no
policy reference (``selected``, ``output_int``), it reports a skip.

What is compared, per captured vector, on the quantized input the unit sees:

- the golden model's selection against the policy's ``selected``, as index sets;
- the golden model's integer output against the capture's ``output_int`` (the exact
  accumulator of the fixed-point path), on the first ``rows`` weight rows.

Tie rule (state the same one in contract.md): among equal magnitudes the lower index is
kept, the policy's ``tie="low_index"``.
"""

from __future__ import annotations

import sys

from config import PARAMS
from topk_matvec import topk_matvec

from agentsparse.bridge import agreement

TIE_RULE = "low_index: among equal |x| the lower index is kept"  # contract.md section 6


def main() -> int:
    rp, res = agreement.start(PARAMS, tie_rule=TIE_RULE, rows=PARAMS["N_OUT"])
    if rp is None or res is None:
        return 0
    w = rp["weight_int"]
    for vec in rp:
        res.vector()
        y, sel, _ = topk_matvec(vec["input_int"], w)
        if "selected" in vec:
            res.selection(vec["index"], sel, vec["selected"], vec["input_int"])
        if "output_int" in vec:
            res.values(vec["index"], "output_int", y, vec["output_int"])
    return agreement.finish(res)


if __name__ == "__main__":
    sys.exit(main())
