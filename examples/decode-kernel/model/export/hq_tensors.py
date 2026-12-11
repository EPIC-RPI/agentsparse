"""The l1b tensors with HADQ's per-layer ``F`` (``hq_f``, int8 [L]): the calibrated export
(``export_cal/tensors_l1b.npz``) plus ``hq_f`` from the float path's largest ``|x|`` at the
transform's input per layer, on 4 windows of the WikiText-2 train split (``had_fx.py``'s
calibration, ``hadfx/run1/cal_absmax.json``), as the kernel's ``dk_emu.hq_scale_exp``: the
largest ``F`` with ``absmax 2^F <= 2^(W-1) - 1``, ``W = 24``.

    python model/hq_tensors.py --cal CAL_ABSMAX.json --out TENSORS.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dk_data import DATA  # noqa: E402

SRC = DATA / "export_cal" / "tensors_l1b.npz"


def scale_exp(absmax: float, w: int = 24) -> int:
    top = (1 << (w - 1)) - 1
    f = -math.ceil(math.log2(absmax / top))
    while math.ldexp(absmax, f) > top:
        f -= 1
    while math.ldexp(absmax, f + 1) <= top:
        f += 1
    assert -128 <= f <= 127
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cal = json.loads(a.cal.read_text())
    hq_f = np.array([scale_exp(x) for x in cal], dtype=np.int8)
    with np.load(SRC) as z:
        t = {k: z[k] for k in z.files}
    assert "hq_f" not in t and len(hq_f) == 16
    t["hq_f"] = hq_f
    np.savez(a.out, **t)
    h = hashlib.sha256()
    with open(a.out, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    print(json.dumps({"out": str(a.out), "sha256": h.hexdigest(), "hq_f": hq_f.tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
