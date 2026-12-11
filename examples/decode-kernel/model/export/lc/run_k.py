"""Runner of the kernel arms of the long-context confirmation (the study's run notes, not published): the new
kernel's arithmetic on Meta's SpinQuant export (the calibrated export, `export_cal/`), one
dense prefill per item serving three decodes, K-dense (the unit's dense call on the paged
image), K-B70 and K-B140 (model/dk_fast_sparse.py ``Decoder`` and ``Decoder.fork``).

The protocol's split (the earlier evaluation's protocol, not published): prompt rows 0 .. N-2 are the
prefill; the last prompt token and every generated token are decode rows; the boundary is
fixed at prefill, ``64 floor((N - 1) / 64)``; greedy; stop at <|eot_id|>, <|eom_id|>,
<|end_of_text|>; ``new`` tokens at most (16 niah, 32 QA).

Cells are ``(task, length, chunk of CHUNK items)``. A process claims a cell by creating
``OUT/claims/<cell>`` (an atomic mkdir) holding ``owner.txt`` (host, pid, GPU, time) and
writes ``OUT/res/<cell>.jsonl`` by rename when the cell is done, so runs resume and need no
session: a cell with a result is skipped; a claim whose owner on this host is dead is taken
over (``--steal-dead``).

    python lc/run_k.py run --items DIR --out DIR [--tasks niah,hotpotqa] [--lengths 4096]
    python lc/run_k.py speed --n 4096 16384        # one item's prefill and decodes, timed
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dk_data import DATA  # noqa: E402
import dk_fast as FA  # noqa: E402
import dk_fast_sparse as FS  # noqa: E402

import dk_config as C  # noqa: E402  (the pinned kernel, via dk_fast_sparse)
import dk_fp as F  # noqa: E402
import dk_pack  # noqa: E402

STOP = (128009, 128008, 128001)
ARMS = {"K-dense": (((8, 8, 4096),), True), "K-B70": (dk_pack.BUDGETS["B70"], False),
        "K-B140": (dk_pack.BUDGETS["B140"], False)}
CHUNK = 10


def load_fast(tensors: Path, device: str, had: str = "") -> FA.Fast:
    """``had``: empty, the float32 Hadamard (the kernel's); else an EXPERIMENT variant of
    ``model/had_fx.py`` (``C:24:-:full``: block float, no calibration)."""
    with np.load(tensors) as z:
        t = {k: z[k] for k in z.files}
    if not had:
        return FA.Fast(t, C.get("l1b"), device=device, hadamard=True, rsqrt_cpu=F.rsqrt)
    import had_fx

    assert had.startswith("C:"), "only the block-float variants need no calibration here"
    f = had_fx.FastHadFx(t, C.get("l1b"), device=device, hadamard=True, rsqrt_cpu=F.rsqrt)
    f.variant, f.compare = had, False
    f.reset_stats()
    return f


def boundary_of(n: int) -> int:
    """The protocol's boundary for a prompt of ``n`` tokens: ``64 floor((n - 1) / 64)``."""
    return 64 * ((n - 1) // 64)


def generate(dec: FS.Decoder, first: int, new: int) -> tuple[list[int], float]:
    tok, out, t0 = int(first), [], time.time()
    for _ in range(new):
        tok = FS.pick(dec.step(tok)["logits"])
        out.append(tok)
        if tok in STOP:
            break
    return out, time.time() - t0


def run_item(fast, ids: list[int], new: int, arms) -> dict:
    n = len(ids)
    dec = FS.Decoder(fast, n_prompt=n - 1, tiers=dk_pack.BUDGETS["B70"], capacity=n + new + 1,
                     boundary=boundary_of(n))
    t0 = time.time()
    dec.prefill(ids[:-1])
    torch.cuda.synchronize()
    rec = {"n": n, "boundary": dec.boundary, "prefill_s": time.time() - t0, "arms": {}}
    decs = [dec.fork(tiers=ARMS[a][0], dense=ARMS[a][1]) for a in arms]
    toks, gen, live = [ids[-1]] * len(arms), [[] for _ in arms], [True] * len(arms)
    t1 = time.time()
    for _ in range(new):                 # the arms' rows together (step_rows, exact per row)
        logits = FS.step_rows(decs, toks)
        toks = [FS.pick(x) for x in logits]
        for i, t in enumerate(toks):
            if live[i]:
                gen[i].append(t)
                live[i] = t not in STOP
        if not any(live):
            break
    ts = time.time() - t1
    for i, a in enumerate(arms):
        rec["arms"][a] = {"ids": gen[i], "decode_s": ts}
    rec["decode_steps"] = max(len(g) for g in gen)
    del decs, dec
    torch.cuda.empty_cache()
    return rec


def owner() -> dict:
    return {"host": socket.gethostname(), "pid": os.getpid(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "time": time.time()}


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def claim(out: Path, cell: str, steal_dead: bool) -> bool:
    d = out / "claims" / cell
    try:
        d.mkdir(parents=True)
    except FileExistsError:
        if not steal_dead:
            return False
        try:
            o = json.loads((d / "owner.txt").read_text())
        except (OSError, ValueError):
            return False
        if o.get("host") != socket.gethostname() or alive(int(o.get("pid", 0))):
            return False
    (d / "owner.txt").write_text(json.dumps(owner()) + "\n")
    return True


def run(a) -> int:
    fast = load_fast(a.tensors, "cuda", a.had)
    out = a.out
    (out / "res").mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    files = sorted(Path(a.items).glob("*.jsonl"))
    order = a.lengths.split(",") if a.lengths else []
    if order:                            # the lengths in the order given (longest first, say)
        files = sorted((f for f in files if f.stem.rsplit("_", 1)[1] in order),
                       key=lambda f: (order.index(f.stem.rsplit("_", 1)[1]), f.name))
    done_any = 0
    for f in files:
        task, L = f.stem.rsplit("_", 1)
        if a.tasks and task not in a.tasks.split(","):
            continue
        items = [json.loads(x) for x in f.read_text().splitlines()]
        for c0 in range(0, len(items), CHUNK):
            cell = f"{task}_{L}_{c0:04d}"
            res = out / "res" / f"{cell}.jsonl"
            if res.exists() or not claim(out, cell, a.steal_dead):
                continue
            lines = []
            for it in items[c0:c0 + CHUNK]:
                r = run_item(fast, it["ids"], it["new"], arms)
                r.update(id=it["id"], task=task, length=int(L))
                lines.append(json.dumps(r))
                print(f"{cell} {it['id']} n={r['n']} prefill {r['prefill_s']:.1f}s "
                      + " ".join(f"{k} {v['decode_s']:.1f}s" for k, v in r["arms"].items()),
                      flush=True)
            tmp = res.with_suffix(".tmp")
            tmp.write_text("\n".join(lines) + "\n")
            os.replace(tmp, res)
            done_any += 1
    print(f"done: {done_any} cells by this process", flush=True)
    return 0


def speed(a) -> int:
    fast = load_fast(a.tensors, "cuda", a.had)
    rng = np.random.default_rng(0)
    out = {}
    for n in a.n:
        ids = [int(x) for x in rng.integers(1000, 120000, n)]
        r = run_item(fast, ids, 32, list(ARMS))
        out[n] = {"prefill_s": r["prefill_s"], "decode_s_all_arms": r["arms"]["K-dense"]["decode_s"],
                  "steps": r["decode_steps"]}
        print(n, out[n], flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({**out, "host": owner()}, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", default="")
    p.add_argument("--lengths", default="")
    p.add_argument("--arms", default="K-dense,K-B70,K-B140")
    p.add_argument("--steal-dead", action="store_true")
    p = sub.add_parser("speed")
    p.add_argument("--n", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--out", type=Path, default=None)
    for p in sub.choices.values():
        p.add_argument("--had", default="", help="EXPERIMENT: a model/had_fx.py variant")
        p.add_argument("--tensors", type=Path,
                       default=DATA / "export_cal" / "tensors_l1b_hq.npz")
    a = ap.parse_args(argv)
    return {"run": run, "speed": speed}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
