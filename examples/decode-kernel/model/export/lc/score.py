"""Scores and statistics of the long-context confirmation (the study's run notes, not published), from the earlier
evaluation's protocol text (its protocol, not published: "Tasks, prompts, scoring" and "Statistic and
what counts"), written here without its scripts.

- **niah**: exact match, 1 when the first run of 7 or more digits in the output equals the
  needle's value, else 0.
- **qa**: LongBench's ``qa_f1_score``: the prediction and each gold answer normalised (lower
  case; punctuation removed; the articles a, an, the removed; white space collapsed),
  token F1, the maximum over the gold answers.
- Per (arm, task, L): the mean over items with a 95 % percentile bootstrap interval over
  items (10,000 resamples, seed 0) and n; paired differences (arm - reference on the same
  items) with the same bootstrap. **Keeps** when the whole interval of the difference lies
  above -0.05, **loses** when it lies below 0 and the point is below -0.05, else
  **unresolved**.

    python lc/score.py --items DIR --k OUT/res --c0 C0/res --out RESULTS.json   (env tmi)
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
from pathlib import Path

import numpy as np

MARGIN = 0.05
STOP = (128009, 128008, 128001)


def niah_em(text: str, value: int) -> int:
    m = re.search(r"\d{7,}", text)
    return int(m is not None and m.group(0) == str(value))


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def qa_f1(pred: str, answers: list[str]) -> float:
    return max(f1(pred, a) for a in answers) if answers else 0.0


def cut(ids: list[int]) -> list[int]:
    """The generated ids up to (not including) the first stop token."""
    out = []
    for t in ids:
        if t in STOP:
            break
        out.append(t)
    return out


def score_item(item: dict, text: str) -> float:
    return float(niah_em(text, item["value"])) if item["task"] == "niah" \
        else qa_f1(text, item["answers"])


def boot(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(diff: np.ndarray) -> str:
    lo, hi = boot(diff)
    if lo > -MARGIN:
        return "keeps"
    if hi < 0 and diff.mean() < -MARGIN:
        return "loses"
    return "unresolved"


def cell(scores: dict[str, float]) -> dict:
    x = np.array(list(scores.values()), dtype=np.float64)
    lo, hi = boot(x)
    return {"mean": float(x.mean()) if len(x) else float("nan"), "lo": lo, "hi": hi,
            "n": len(x)}


def paired(a: dict[str, float], b: dict[str, float]) -> dict:
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids], dtype=np.float64)
    lo, hi = boot(d)
    return {"mean": float(d.mean()) if len(d) else float("nan"), "lo": lo, "hi": hi,
            "n": len(d), "verdict": verdict(d) if len(d) else "n/a",
            "same_text": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--k", type=Path, nargs="*", default=[])
    ap.add_argument("--c0", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import items as IT

    tok = IT.HFTok()
    items = {}
    for f in a.items.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            it = json.loads(line)
            items[it["id"]] = it
    sc: dict = collections.defaultdict(dict)       # (arm, task, L) -> {id: score}
    texts: dict = collections.defaultdict(dict)
    for d in [*a.k, *a.c0]:
        for f in sorted(Path(d).glob("*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                it = items[r["id"]]
                for arm, v in r["arms"].items():
                    text = tok.decode(cut(v["ids"]))
                    key = (arm, it["task"], it["length"])
                    sc[key][r["id"]] = score_item(it, text)
                    texts[key][r["id"]] = text
    out = {"cells": {}, "paired": {}}
    for (arm, task, L), s in sorted(sc.items()):
        out["cells"][f"{arm}|{task}|{L}"] = cell(s)
    for (arm, task, L), s in sorted(sc.items()):
        for ref in ("C0", "K-dense"):
            if arm == ref or arm == "C0" or (ref, task, L) not in sc:
                continue
            p = paired(s, sc[(ref, task, L)])
            ids = sorted(set(s) & set(sc[(ref, task, L)]))
            p["same_text"] = (sum(texts[(arm, task, L)][i] == texts[(ref, task, L)][i]
                                  for i in ids) / len(ids)) if ids else None
            out["paired"][f"{arm}-{ref}|{task}|{L}"] = p
    out["texts"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in texts.items()}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["cells"].items():
        print(f"{k}: {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] ({v['n']})")
    for k, v in out["paired"].items():
        print(f"{k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] ({v['n']}) "
              f"{v['verdict']}, same text {v['same_text']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
