"""Markdown tables of score.py's RESULTS.json (the study's run notes, not published): per task, the arms by length
(mean [95 % CI] (n)), then the paired differences against K-dense and against C0 with the
protocol's keeps / loses / unresolved.

    python lc/table.py RESULTS.json
"""

from __future__ import annotations

import json
import sys

ARMS = ("C0", "K-dense", "K-B70", "K-B140")
TASKS = (("niah", "niah, multi-key needle, exact match"), ("hotpotqa", "HotpotQA, F1"),
         ("2wikimqa", "2WikiMQA, F1"))
LS = (4096, 8192, 16384)


def fmt(c):
    return f"{c['mean']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}] ({c['n']})" if c else "-"


def fd(c):
    return (f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['verdict']}"
            if c else "-")


def main(path: str) -> None:
    d = json.load(open(path))
    cells, pr = d["cells"], d["paired"]
    for task, title in TASKS:
        print(f"**{title}**\n")
        print("| arm | 4k | 8k | 16k |\n|---|---|---|---|")
        for a in ARMS:
            print(f"| {a} | " + " | ".join(fmt(cells.get(f"{a}|{task}|{L}")) for L in LS) + " |")
        print("\n| difference | 4k | 8k | 16k |\n|---|---|---|---|")
        for a, ref in (("K-dense", "C0"), ("K-B70", "C0"), ("K-B140", "C0"),
                       ("K-B70", "K-dense"), ("K-B140", "K-dense")):
            print(f"| {a} - {ref} | " + " | ".join(fd(pr.get(f"{a}-{ref}|{task}|{L}"))
                                                   for L in LS) + " |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
