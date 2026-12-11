"""Golden vectors of d_qkv for the C testbench (tb/hls/tb_d_qkv.cpp) and the stall harness.

`asp regress` runs `python model/gen_vectors.py --out DIR` with the point's parameters in
the environment. One directory per case of ``dk_cases`` (the emulator's decode at the
point, toy-B or toy-D, and the error path): every input stream as ``<s>.bin`` (each word
ceil(W / 32) little-endian uint32 chunks) with ``<s>_n`` in meta.json, every output as
``<s>_ref.bin`` with ``<s>_ref_care.bin`` (uint8, all 1: every word is defined), the done
tokens as ``done_ref.bin``, and the same words as ``<s>.hex`` (one word a line).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from agentsparse.flow import vectors

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import dk_cases  # noqa: E402
import dk_qkv as Q  # noqa: E402
from config import PARAMS  # noqa: E402


def width(s: str, w_e: int) -> int:
    if s in ("cmd", "done"):
        return 128
    if s == "qkv_r":
        return 32 * w_e + 1
    if s.startswith("kv_ack") or s == "asig":
        return 32
    return 257


def chunks(words: list[int], w: int) -> np.ndarray:
    k = -(-w // 32)
    return np.array([(x >> (32 * i)) & 0xFFFFFFFF for x in words for i in range(k)],
                    dtype=np.uint32)


def main() -> int:
    out = vectors.cli_out(__doc__)
    w_e = PARAMS["W_E"]
    written, hexes = {}, {}
    for c in dk_cases.cases(PARAMS):
        arrays, meta, hx = {}, {"task": Q.UNIT}, {}

        def put(name, words, w, care=False):
            arrays[name] = chunks(words, w)
            meta[f"{name}_n"] = len(words)
            if care:
                arrays[f"{name}_care"] = np.ones(len(words), dtype=np.uint8)

        put("cmd", c.cmds, 128)
        hx["cmd"] = c.cmds
        for s in ["qkv_r", "kvtab_rd"] + [f"kv_ack{j}" for j in range(PARAMS["N_KV"])]:
            put(s, c.inputs.get(s, []), width(s, w_e))
            hx[s] = c.inputs.get(s, [])
        for s, words in c.run.outputs.items():
            put(f"{s}_ref", words, width(s, w_e), care=True)
            hx[s] = words
        put("done_ref", c.run.done, 128, care=True)
        hx["done"] = c.run.done
        written[c.name] = (arrays, meta)
        hexes[c.name] = hx
    for name in vectors.write(out, written):
        for s, words in hexes[name].items():
            d = -(-width(s, w_e) // 4)
            (Path(out) / name / f"{s}.hex").write_text("".join(f"{w:0{d}x}\n" for w in words))
        print(f"{name}: {written[name][1]['cmd_n']} commands")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
