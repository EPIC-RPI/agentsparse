"""LC-K1 with the HADQ Hadamard against LC-K1 with the float one, item by item: per (arm,
task, length) the paired difference HADQ - float (score.py's bootstrap and verdict) and the
share of identical outputs. Also writes score.py's tables for the HADQ run.

    python lc/compare_hadq.py --items DIR --float K/res --hadq K_HADQ/res --out OUT.json (env tmi)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import score as S


def load(items: dict, d: Path, tok) -> tuple[dict, dict]:
    sc, tx = collections.defaultdict(dict), collections.defaultdict(dict)
    for f in sorted(d.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            it = items[r["id"]]
            for arm, v in r["arms"].items():
                text = tok.decode(S.cut(v["ids"]))
                sc[(arm, it["task"], it["length"])][r["id"]] = S.score_item(it, text)
                tx[(arm, it["task"], it["length"])][r["id"]] = text
    return sc, tx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--float", dest="flt", type=Path, required=True)
    ap.add_argument("--hadq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import items as IT

    tok = IT.HFTok()
    items = {}
    for f in a.items.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            it = json.loads(line)
            items[it["id"]] = it
    fs, ft = load(items, a.flt, tok)
    hs, ht = load(items, a.hadq, tok)
    out = {}
    for key in sorted(set(fs) & set(hs)):
        ids = sorted(set(fs[key]) & set(hs[key]))
        p = S.paired({i: hs[key][i] for i in ids}, {i: fs[key][i] for i in ids})
        p["same_text"] = sum(ht[key][i] == ft[key][i] for i in ids) / len(ids)
        p["hadq_mean"] = sum(hs[key][i] for i in ids) / len(ids)
        p["float_mean"] = sum(fs[key][i] for i in ids) / len(ids)
        out["|".join(map(str, key))] = p
        print(f"{'|'.join(map(str, key))}: hadq {p['hadq_mean']:.3f} float {p['float_mean']:.3f} "
              f"diff {p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] {p['verdict']} "
              f"same text {p['same_text']:.2f} (n {len(ids)})")
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
