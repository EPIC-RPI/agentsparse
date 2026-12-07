"""``tmi emu``: inspect a cell's netlist emulation and run its evaluations on vectors.

``tmi emu info MANIFEST``
    gates, ops, flip-flops removed, the mode ``auto`` picks for wide operands (and why),
    whether the CUDA kernel can be built here.

``tmi emu check MANIFEST --vectors IN.npz --out OUT.npz``
    the per-product output of every evaluation path on the operand pairs ``a``, ``b`` of
    ``IN.npz`` (int64): ``numpy`` (the reference word evaluator), ``torch`` (the fallback),
    ``cuda`` (the generated kernel, when it can be built) and ``correction`` (when the form
    is proved), written to ``OUT.npz`` as ``y_<path>``. It also runs every accumulation
    kernel (CUDA, torch, correction) on a random layer and compares it with sums of the
    NumPy per-product outputs. The comparison with the twin and the RTL is the caller's
    (``asp replay emu``), which then writes the verdict into the manifest's
    ``equivalence``. Prints one JSON object.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np


def _layer_check(emu: Any, corr: Any, seed: int = 1) -> dict[str, Any]:
    """Every accumulation kernel against sums of NumPy per-product outputs on one random
    layer (odd sizes, so padding is exercised)."""
    import torch

    from . import netlist as N
    from . import netlist_cuda as C
    from .intkernels import key_table_matmul

    nl, signed = emu.netlist, emu.signed
    rng = np.random.default_rng(seed)
    lo_a, hi_a = N.operand_range(nl.w_a, signed)
    lo_b, hi_b = N.operand_range(nl.w_b, signed)
    m, n_in, o = 67, 301, 70
    x = rng.integers(lo_a, hi_a + 1, (m, n_in))
    w = rng.integers(lo_b, hi_b + 1, (o, n_in))
    ref = N.eval_vectors_numpy(nl, np.repeat(x[:, None, :], o, 1).ravel(),
                               np.repeat(w[None], m, 0).ravel(), signed)
    ref = ref.reshape(m, o, n_in).sum(-1)
    y00 = N.cell_at_zero(nl, signed)
    out: dict[str, Any] = {"shape": [m, n_in, o]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xt, wt = torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev)
    got = N.bitslice_matmul_torch(xt, N.planes_torch(wt, nl.w_b), nl, signed, y00, n_in)
    out["mm_torch"] = int(np.count_nonzero(got.cpu().numpy() != ref))
    ok, why = C.available()
    if ok:
        k = C.CudaNetlist(nl, signed)
        wp, _ = k.weight_planes(wt)
        out["mm_cuda"] = int(np.count_nonzero(
            k.matmul(xt, wp, o, n_in, y00).cpu().numpy() != ref))
    else:
        out["mm_cuda"] = f"skipped: {why}"
    if corr is not None:
        exact = x @ w.T
        extra = key_table_matmul(corr.keys(xt, corr.a_bits), corr.keys(wt, corr.b_bits),
                                 corr.table).cpu().numpy()
        out["mm_correction"] = int(np.count_nonzero(exact + extra != ref))
    return out


def cmd_emu(args: argparse.Namespace) -> None:
    import sys

    from .spec import SpecError

    try:
        _emu(args)
    except SpecError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


def _emu(args: argparse.Namespace) -> None:
    from . import netlist as N
    from . import netlist_cuda as C

    emu = N.load_manifest(args.manifest)
    nl = emu.netlist
    started = time.perf_counter()
    mode, corr, how = N.choose_mode(nl, emu.signed, small=False)
    info: dict[str, Any] = {
        "manifest": str(emu.path), "cell": emu.label, **nl.describe(),
        "netlist_sha256": emu.netlist_sha256, "signed": emu.signed,
        "cell_at_zero": N.cell_at_zero(nl, emu.signed),
        "wide_operand_mode": mode, "mode_reason": how,
        "correction": corr.describe() if corr is not None else None,
        "analysis_s": round(time.perf_counter() - started, 3),
        "equivalence": emu.equivalence or None,
    }
    ok, why = C.available()
    info["cuda"] = "available" if ok else f"unavailable: {why}"
    if args.emu_cmd == "info":
        print(json.dumps(info, indent=1, default=str))
        return
    import torch

    vec = np.load(args.vectors)
    a, b = vec["a"].astype(np.int64), vec["b"].astype(np.int64)
    outs: dict[str, np.ndarray] = {}
    times: dict[str, float] = {}

    def timed(name: str, fn: Any) -> None:
        t0 = time.perf_counter()
        outs[f"y_{name}"] = np.asarray(fn(), dtype=np.int64)
        times[name] = round(time.perf_counter() - t0, 3)

    timed("numpy", lambda: N.eval_vectors_numpy(nl, a, b, emu.signed))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    timed("torch", lambda: N.eval_vectors_torch(
        nl, torch.from_numpy(a).to(dev), torch.from_numpy(b).to(dev), emu.signed).cpu().numpy())
    if ok:
        k = C.CudaNetlist(nl, emu.signed)
        info["cuda_kernel"] = k.describe()
        timed("cuda", lambda: k.vectors(torch.from_numpy(a), torch.from_numpy(b)).cpu().numpy())
    if corr is not None:
        timed("correction", lambda: corr.apply(a, b))
    np.savez(args.out, **outs)
    info["paths"] = sorted(n.removeprefix("y_") for n in outs)
    info["path_seconds"] = times
    info["vectors"] = int(a.size)
    info["layer_check"] = _layer_check(emu, corr)
    info["torch_device"] = dev
    print(json.dumps(info, indent=1, default=str))


def register(sub: Any, common: argparse.ArgumentParser) -> None:
    s = sub.add_parser("emu", parents=[common],
                       help="a cell's netlist emulation: info, or every path on vectors")
    esub = s.add_subparsers(dest="emu_cmd", required=True)
    q = esub.add_parser("info", help="gates, mode choice, CUDA availability")
    q.add_argument("manifest", help="<cell>.emu.json")
    q.set_defaults(func=cmd_emu)
    q = esub.add_parser("check", help="every evaluation path on the operand pairs of a file")
    q.add_argument("manifest", help="<cell>.emu.json")
    q.add_argument("--vectors", required=True, help=".npz with int64 arrays a and b")
    q.add_argument("--out", required=True, help=".npz to write y_<path> arrays to")
    q.set_defaults(func=cmd_emu)
