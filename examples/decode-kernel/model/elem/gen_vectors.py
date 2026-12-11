"""Golden vectors for the C testbench (tb/hls/tb_main.cpp) and the stall harness.

`asp regress` runs `python model/gen_vectors.py --out DIR` with the point's parameters in
the environment. The task is the study's `[study] top` (one Vitis top a run, a framework limitation noted by the study),
or `DK_TASK` when set. Written per point (never committed):

With `TB_BENCH = 1` only the case `bench` is written: one command of the l1b length and
END, so that a co-simulation's cycles are those of one vector. Otherwise:

- case `own`: the own float functions' operands, golden results and non-finite flags
  (`<fn>_a.bin`, `<fn>_b.bin`, `<fn>_ref.bin`, `<fn>_bad.bin`), meta `task = 0`;
- one directory per case of the task (model/dk_cases.py): every input stream as
  `<s>.bin` (each word ceil(W / 32) little-endian uint32 chunks) with `<s>_n` in
  meta.json, every output as `<s>_ref.bin` with `<s>_ref_care.bin` (uint8, 0 where the
  value is not defined), the done tokens as `done_ref.bin` with `done_ref_care.bin`, and
  the same words as `<s>.hex` (one word a line, the whole port word, `last` included) for
  `asp harness stall`.
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

import numpy as np
from agentsparse.flow import vectors

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import dk_cases  # noqa: E402
import dk_elem as D  # noqa: E402
from config import PARAMS  # noqa: E402


def task_name() -> str:
    env = os.environ.get("DK_TASK", "").strip()
    if env:
        return env
    return tomllib.loads((MODEL.parent / "study.toml").read_text())["study"]["top"]


def chunks(words: list[int], width: int) -> np.ndarray:
    k = -(-width // 32)
    return np.array([(w >> (32 * i)) & 0xFFFFFFFF for w in words for i in range(k)],
                    dtype=np.uint32)


def case_arrays(c: dk_cases.Case, w_e: int) -> tuple[dict, dict, dict[str, list[int]]]:
    arrays, meta, hexes = {}, {"task": D.TB_ID.get(c.task, D.UNIT[c.task]), "n": c.n}, {}

    def put(name: str, words: list[int], width: int, care: list[bool] | None = None):
        arrays[name] = chunks(words, width)
        meta[f"{name}_n"] = len(words)
        if care is not None:
            arrays[f"{name}_care"] = np.array(care, dtype=np.uint8)

    put("cmd", c.cmds, 128)
    hexes["cmd"] = c.cmds
    for s, words in c.inputs.items():
        put(s, words, D.width(s, w_e))
        hexes[s] = words
    for s, words in c.run.outputs.items():
        put(f"{s}_ref", words, D.width(s, w_e), c.run.care[s])
        hexes[s] = words
    put("done_ref", c.run.done, 128, c.run.done_care)
    hexes["done"] = c.run.done
    return arrays, meta, hexes


def caps_for(task: str) -> dict:
    """The kernel's captured tensors, when the kernel study is beside this one."""
    import kernel_caps

    if kernel_caps.kernel_root() is None:
        print("note: decode-kernel not found; no captured-tensor cases")
        return {}
    return {cfg: kernel_caps.load(cfg) for cfg in kernel_caps.MANIFESTS}


def main() -> int:
    out = vectors.cli_out(__doc__)
    task = task_name()
    if task not in dk_cases.CASES:
        raise SystemExit(f"gen_vectors: no cases for task {task!r} ({sorted(dk_cases.CASES)})")
    w_e = PARAMS["W_E"]
    if PARAMS["TB_BENCH"]:  # one command of the l1b length: the co-simulation's cycles
        written, cases = {}, dk_cases.bench_case(task, PARAMS)
    else:
        written = {"own": dk_cases.own_case(PARAMS)}
        cases = dk_cases.CASES[task](PARAMS, caps_for(task))
    hex_of = {}
    for name, c in cases.items():
        arrays, meta, hexes = case_arrays(c, w_e)
        written[name] = (arrays, meta)
        hex_of[name] = hexes
    for name in vectors.write(out, written):
        for s, words in hex_of.get(name, {}).items():
            width = 128 if s in ("cmd", "done") else D.width(s, w_e)
            digits = -(-width // 4)
            (Path(out) / name / f"{s}.hex").write_text(
                "".join(f"{w:0{digits}x}\n" for w in words))
        m = written[name][1]
        print(f"{name}: task {m['task']}" + (f" n={m['n']}" if "n" in m else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
