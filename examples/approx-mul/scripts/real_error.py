"""Error of every variant on the operands the model actually multiplies (contract A5).

For one capture, the pairs a dot product multiplies are (x[t, n], w[r, n]) for every token
t, weight row r and feature n. Their joint histogram is H = sum_n outer(hx_n, hw_n), with
hx_n, hw_n the value counts of feature n over tokens and rows, so the per-product metrics
below are exact over every product of the captured tokens, weight rows and 5,632
features, not a sample. The dot products
themselves are evaluated in full (every token against every captured weight row, all
5,632 features) by table lookup in the cell's twin.

usage: python scripts/real_error.py [LAYER ...] [CELL ...]   (default: layers 1 10 20, every
variant; a CELL may also be the library's mul_trunc6, the comparison point; records appended)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from agentsparse import results
from agentsparse.bridge import load as load_capture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import or_cells  # noqa: E402
from approx_mul import all_pairs  # noqa: E402

LO = -128


LIBRARY = {"mul_trunc6": {"name": "mul_trunc6", "form": "bw-truncated", "k": 6, "c": 0}}


def table(v: dict) -> np.ndarray:
    a, b = all_pairs(8)
    if v["name"] in LIBRARY:
        from agentsparse.harness import cells
        return cells.product_table(v["name"])
    return getattr(or_cells, v["name"])(a, b).reshape(256, 256)


def joint_hist(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """H[a - LO, b - LO] = number of products a * b the layer's dot products perform."""
    n = x.shape[1]
    hx = np.zeros((n, 256), dtype=np.int64)
    hw = np.zeros((n, 256), dtype=np.int64)
    cols = np.arange(n)
    np.add.at(hx, (np.broadcast_to(cols, x.shape), x - LO), 1)
    np.add.at(hw, (np.broadcast_to(cols, w.shape), w - LO), 1)
    return hx.T.astype(np.float64) @ hw.astype(np.float64)


def product_metrics(t: np.ndarray, h: np.ndarray) -> dict[str, float]:
    a, b = all_pairs(8)
    exact = (a * b).reshape(256, 256).astype(np.float64)
    err = t.astype(np.float64) - exact
    tot = h.sum()
    nz = exact != 0
    return {
        "error_rate": float(h[err != 0].sum() / tot),
        "med": float((h * np.abs(err)).sum() / tot),
        "bias": float((h * err).sum() / tot),
        "mred": float((h[nz] * np.abs(err[nz]) / np.abs(exact[nz])).sum() / h[nz].sum()),
    }


def dot_metrics(t: np.ndarray, x: np.ndarray, w: np.ndarray, y0: np.ndarray
                ) -> dict[str, float]:
    y = np.empty_like(y0)
    wi = w - LO
    for i in range(x.shape[0]):
        y[i] = t[(x[i] - LO)[None, :], wi].sum(axis=1)  # row i against every weight row
    err = (y - y0).astype(np.float64)
    ref = y0.astype(np.float64)
    noise = float(np.mean(err**2))
    return {
        "dot_sqnr_db": (float("inf") if noise == 0
                        else float(10 * np.log10(np.mean(ref**2) / noise))),
        "dot_rel_err": float(np.mean(np.abs(err)) / np.mean(np.abs(ref))),
        "dot_bias_rel": float(np.mean(err) / np.mean(np.abs(ref))),
    }


UNITS = {"error_rate": "fraction", "med": "lsb", "bias": "lsb", "mred": "fraction",
         "dot_sqnr_db": "dB", "dot_rel_err": "fraction", "dot_bias_rel": "fraction"}


def main(layers: list[int], names: list[str]) -> None:
    pool = {v["name"]: v for v in or_cells.VARIANTS} | LIBRARY
    todo = [pool[n] for n in names] if names else list(or_cells.VARIANTS)
    tables = {v["name"]: table(v) for v in todo}
    for layer in layers:
        stem = ROOT / "captures" / f"model.layers.{layer}.mlp.down_proj"
        cap = load_capture(stem)
        arrays, manifest = cap.arrays, cap.manifest
        x = np.asarray(arrays["input_int"], dtype=np.int64)
        w = np.asarray(arrays["weight_int"], dtype=np.int64)
        y0 = x @ w.T  # exact int64
        assert (y0 == np.asarray(arrays["output_int"], dtype=np.int64)).all()
        h = joint_hist(x, w)
        workload = (f"{manifest['model']}:{stem.name}:{x.shape[0]}tok x "
                    f"{w.shape[0]}rows")
        for v in todo:
            t = tables[v["name"]]
            m = {**product_metrics(t, h), **dot_metrics(t, x, w, y0)}
            rec = results.record(
                ROOT, link="function", tier="model", unit=v["name"], variant=v["name"],
                role="baseline" if v["k"] == 0 else "candidate", workload=workload,
                params={"SCOPE": "workload", "FORM": v["form"], "K": v["k"], "C": v["c"],
                        "LAYER": layer},
                metrics={k: (val, UNITS[k]) for k, val in m.items() if np.isfinite(val)},
                tools={"numpy": np.__version__},
                note="per-product metrics over every product the layer's dot products "
                     "perform (joint histogram); dot_* over every captured token x weight "
                     "row, all 5632 features, against the exact int64 accumulator")
            results.append(ROOT, rec)
            print(f"L{layer} {v['name']:16s} med {m['med']:8.3f} bias {m['bias']:8.3f} "
                  f"mred {m['mred']:.4f} sqnr {m['dot_sqnr_db']:7.2f} dB "
                  f"bias_rel {m['dot_bias_rel']:+.4f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([int(a) for a in args if a.isdigit()] or [1, 10, 20],
         [a for a in args if not a.isdigit()])
