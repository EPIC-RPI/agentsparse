"""Golden vectors for the hls flavor's C testbench (tb/hls/tb_sparsify_hls.cpp).

`asp regress` runs `python model/gen_vectors.py --out DIR` with the point's parameters in
the environment. One case per directory: x.bin (int32 elements), mag_ref.bin (uint32,
golden magnitude: the vector file of the magnitude stage), out_ref.bin (int32),
keep_ref.bin (uint8), and meta n / threshold / kept_count / kept_total. The unit is
free-running and its counter runs across the cases in the order they are written, so
`kept_total` is the golden count after this case and every case before it. The
testbench compares against these and never re-derives an expected value.
"""

from __future__ import annotations

import numpy as np
from agentsparse.flow import vectors
from config import PARAMS
from sparsify import DATA_MAX, DATA_MIN, THRESH_MAX, kept_count, magnitude, sparsify_stream

# Elements travel as int32 in the vector files whatever DATA_W is (the testbench converts
# to the exact-width data_t), so DATA_W up to 31 is covered; wider is refused, not
# silently truncated.
MAX_DATA_W = 31


def cases() -> dict[str, tuple[list[int], int]]:
    """name -> (elements, threshold); the random case is TB_N_MAX long. Every value and
    threshold follows from PARAMS (THRESH_MAX, DATA_MIN/MAX)."""
    rng = np.random.default_rng(7)
    n = PARAMS["TB_N_MAX"]
    return {
        "edge": ([0, 1, -1, 5, -5, 4, -4, DATA_MAX, DATA_MIN], 5),
        "thr0": ([0, 7, -7, DATA_MIN], 0),
        "thrmax": ([DATA_MAX, -DATA_MAX, DATA_MIN, 0, THRESH_MAX - 1], THRESH_MAX),
        "random": ([int(v) for v in rng.integers(DATA_MIN, DATA_MAX + 1, size=n)],
                   THRESH_MAX // 2),
    }


def main() -> int:
    out = vectors.cli_out(__doc__)
    if PARAMS["DATA_W"] > MAX_DATA_W:
        raise SystemExit(f"DATA_W={PARAMS['DATA_W']}: the vector files carry int32 elements "
                         f"(at most {MAX_DATA_W} bits)")
    written = {}
    total = 0
    for name, (values, threshold) in cases().items():
        x = np.array(values, dtype=np.int32)
        ref, keep, count = sparsify_stream(x, threshold)
        total = kept_count(keep, start=total)
        arrays = {"x": x, "mag_ref": magnitude(x).astype(np.uint32),
                  "out_ref": ref.astype(np.int32), "keep_ref": keep.astype(np.uint8)}
        written[name] = (arrays, {"n": x.size, "threshold": threshold, "kept_count": count,
                                  "kept_total": total})
    for name in vectors.write(out, written):
        meta = written[name][1]
        print(f"{name}: n={meta['n']} threshold={meta['threshold']} kept={meta['kept_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
