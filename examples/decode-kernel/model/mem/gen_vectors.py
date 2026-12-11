"""Golden vectors of the memory tasks (``model/mem_cases.py``), read by the C testbench
(``tb/hls/tb_main.cpp``), the TAPA host (``tapa/host.cpp``) and the back-pressure check
(``tapa/stall.sh``).

``asp regress`` runs ``python model/gen_vectors.py --out DIR`` with the point's
parameters in the environment. One directory per case:

- ``<stream>.bin``: the stream's words, each little-endian in ``ceil(bits / 8)`` bytes
  (``mem_cases.WIDTH``), and ``<stream>.hex``: one word a line (the back-pressure
  check's format; on an address channel the byte address TAPA's task writes, with base
  0: beat index x 32, token index x 4);
- ``mem.bin`` (the image the task reads), ``mem_after.bin`` (what a writer must leave),
  ``tok.bin`` (e_rd's forced tokens);
- ``meta.json``: ``task`` (index in ``TASKS``), ``n_<stream>`` per stream, the scalars.

The joined case ``kvjoin_*`` (kv_app and kv_mem in one TAPA graph) is written only with
``DK_TAPA=1``: the C testbench runs one task at a time.
"""

from __future__ import annotations

import os

import mem_cases as C
import numpy as np
from agentsparse.flow import vectors

TASKS = ["w_rd", "kv_mem", "kv_app", "g_rd", "r_rd", "e_rd", "kv_join", "rmux", "p_wr", "t_rd",
         "sb_rd", "sb_rw", "sba_join", "sbb_join", "sba_gate", "sbb_race"]
ADDR_SCALE = {"ra": 32, "wa": 32, "ta": 4}


def main() -> int:
    out = vectors.cli_out(__doc__)
    only = os.environ.get("DK_TASK", "").strip()
    written = {}
    for name, (task, job, mems, scalars) in C.all_cases().items():
        if only and task != only:
            continue
        if task in ("kv_join", "sba_join", "sbb_join", "sba_gate", "sbb_race") and not os.environ.get("DK_TAPA"):
            continue  # a two-task graph: TAPA only (tapa/dk_mem_tests.cpp KvTop)
        ins, outs = C.PORTS[task]
        arrays = {s: C.pack_words(s, job[s]) for s in ins + outs}
        arrays.update({k: np.frombuffer(v, dtype=np.uint8) for k, v in mems.items()})
        meta = {"task": TASKS.index(task), **{f"n_{s}": len(job[s]) for s in ins + outs},
                **{f"bytes_{k}": len(v) for k, v in mems.items()}, **scalars}
        written[name] = (arrays, meta)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for s in ins + outs:
            k = ADDR_SCALE.get(s, 1)
            (d / f"{s}.hex").write_text("".join(f"{w * k:x}\n" for w in job[s]))
    for name in vectors.write(out, written):
        m = written[name][1]
        print(f"{name}: {TASKS[m['task']]} " + " ".join(
            f"{k[2:]}={v}" for k, v in m.items() if k.startswith("n_")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
