"""Items of the long-context confirmation (the study's run notes, not published), built from the earlier evaluation's
protocol text (a project note (not published), "Tasks, prompts, scoring"),
not from its files or scripts (those are not opened). Every choice the text leaves open is
stated here and in the study's run notes as a deviation.

- Prompt: the Llama-3 chat format, one user turn, no system turn, then the assistant
  header and the task's assistant prefix. A prompt holds at most ``L - 32`` tokens.
- **niah** (RULER ``niah_multikey_1`` style): a PG-19 haystack (the 100 books of the public
  test split; the earlier set of 77 books is not available), four needles "One of the
  special magic numbers for {key} is: {7 digits}." with four different keys (two-word keys
  from this file's word lists: a choice of this builder), each inserted after a sentence
  end; the asked key's needle at depth ``d`` in {0.05, 0.25, 0.5, 0.75, 0.95}, the three
  distractors at random depths at least 0.05 from it; 20 items a depth, 100 a length.
- **qa**: LongBench ``hotpotqa`` and ``2wikimqa`` (the cached ``Xnhyacinth/LongBench``
  parquet, 200 test examples each; examples 0..99 in the first pass), the set's own
  prompt. Packing to ``L``: passages holding a gold answer (at least 4 characters, case and
  space normalised) are kept (if they alone do not fit, dropped at random down to one; an
  example whose one answer passage does not fit is left out at that ``L``; an example with
  no such passage, a yes/no answer for instance, keeps none); the others
  are dropped at random until the prompt fits; if the example falls short of ``L``,
  passages of other examples of the set that hold none of its answers are inserted at
  random positions while they fit. Passages are renumbered in order.

Every random choice is seeded by ``(task, L, item)``. ``tok`` is anything with
``encode(text) -> list[int]`` (no special tokens added) and ``decode(ids) -> str``.

    python lc/items.py --out DIR [--lengths 4096 8192 16384] [--qa-n 100]   (env tmi)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dk_data import DATA, HF_HUB  # noqa: E402

TOK = HF_HUB / "models--meta-llama--Llama-3.2-1B-Instruct"
PG19 = DATA / "pg19_test"   # PG-19's test split, saved locally
LONGBENCH = HF_HUB / ("datasets--Xnhyacinth--LongBench/"
                      "snapshots/944462f8d7475c8c153be22f890a299fe30254ee")
ROOM = 32
NEW = {"niah": 16, "hotpotqa": 32, "2wikimqa": 32}
DEPTHS = (0.05, 0.25, 0.5, 0.75, 0.95)
PER_DEPTH = 20
SEEDS = {"niah": 101, "hotpotqa": 102, "2wikimqa": 103}

HEAD = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
MID = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

NIAH_PRE = ("Some special magic numbers are hidden within the following text. Make sure to "
            "memorize it. I will quiz you about the numbers afterwards.\n")
NIAH_Q = "\nWhat is the special magic number for {key} mentioned in the provided text?"
NIAH_A = "The special magic number for {key} mentioned in the provided text is"
NEEDLE = "One of the special magic numbers for {key} is: {value}."

ADJ = ("amber brave calm dusty eager faint gentle hollow icy jolly keen lively mellow noble "
       "odd proud quiet rapid silent tidy upper vivid warm young zealous bold crisp damp "
       "early fierce grand humble").split()
NOUN = ("anchor badger cactus dolphin ember falcon garnet harbor island jaguar kettle "
        "lantern meadow nectar orchard pebble quarry raven saddle thistle umbrella valley "
        "walnut yarrow zephyr beacon canyon delta engine fossil glacier hammock").split()

QA_HEAD = ("Answer the question based on the given passages. Only give me the answer and do "
           "not output any other words.\n\nThe following are given passages.\n")
QA_TAIL = ("\n\nAnswer the question based on the given passages. Only give me the answer and "
           "do not output any other words.\n\n")


def chat(user: str, prefix: str = "") -> str:
    return HEAD + user + MID + prefix


# ------------------------------------------------------------------------------ niah
def sentence_ends(text: str) -> list[int]:
    """Character positions just after a sentence end ('.', '!' or '?' followed by white
    space)."""
    return [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]


def insert_needles(hay: str, needles: list[tuple[float, str]]) -> str:
    """``hay`` with each ``(depth, sentence)`` inserted, after the sentence end nearest the
    depth's character position (the start when there is none)."""
    ends = sentence_ends(hay) or [0]
    at = []
    for d, s in needles:
        want = d * len(hay)
        pos = min(ends, key=lambda e: abs(e - want))
        at.append((pos, s))
    out, last = [], 0
    for pos, s in sorted(at, key=lambda x: x[0]):
        out += [hay[last:pos], " " + s]
        last = pos
    out.append(hay[last:])
    return "".join(out)


def niah_item(tok, books: list[list[int]], L: int, depth: float, k: int, seed: int) -> dict:
    """One needle item: keys, values, distractor depths and the haystack's book drawn from
    ``(seed, L, depth, k)``; the haystack is the longest book prefix that fits."""
    rng = np.random.default_rng([seed, L, int(depth * 100), k])
    keys = []
    while len(keys) < 4:
        w = f"{ADJ[rng.integers(len(ADJ))]}-{NOUN[rng.integers(len(NOUN))]}"
        if w not in keys:
            keys.append(w)
    values = [int(v) for v in rng.choice(np.arange(1_000_000, 10_000_000), 4, replace=False)]
    others = []
    while len(others) < 3:
        d = float(rng.uniform(0.02, 0.98))
        if abs(d - depth) >= 0.05:
            others.append(d)
    b0 = int(rng.integers(len(books)))
    hay_ids: list[int] = []
    b = b0
    while len(hay_ids) < L:                       # books in order from b0 until long enough
        hay_ids += books[b % len(books)]
        b += 1
    key, value = keys[0], values[0]
    needles = [(depth, NEEDLE.format(key=key, value=value))] + [
        (d, NEEDLE.format(key=kk, value=vv)) for d, kk, vv in zip(others, keys[1:], values[1:])]
    lo, hi = 0, L
    best = None
    while lo <= hi:                               # the longest haystack prefix that fits
        mid = (lo + hi) // 2
        hay = tok.decode(hay_ids[:mid])
        text = chat(NIAH_PRE + insert_needles(hay, needles) + NIAH_Q.format(key=key),
                    NIAH_A.format(key=key))
        ids = tok.encode(text)
        if len(ids) <= L - ROOM:
            best, lo = ids, mid + 1
        else:
            hi = mid - 1
    return {"id": f"niah_{L}_{int(depth * 100):02d}_{k:02d}", "task": "niah", "length": L,
            "depth": depth, "key": key, "value": value, "ids": best, "new": NEW["niah"],
            "book": b0}


# ------------------------------------------------------------------------------ qa
def norm(s: str) -> str:
    return " ".join(s.lower().split())


def split_passages(context: str) -> list[str]:
    """The passages of a LongBench context (its set's header and trailer removed)."""
    if not context.startswith(QA_HEAD) or not context.endswith(QA_TAIL):
        raise ValueError("not this set's context format")
    body = context[len(QA_HEAD):-len(QA_TAIL)]
    parts = re.split(r"(?:^|\n)Passage \d+:\n", body)
    return [p for p in parts if p.strip()]


def qa_prompt(passages: list[str], question: str, prefix: str) -> str:
    body = "\n".join(f"Passage {i + 1}:\n{p}" for i, p in enumerate(passages))
    return chat(QA_HEAD + body + QA_TAIL + question + prefix)


def holds(p: str, answers: list[str]) -> bool:
    n = norm(p)
    return any(len(norm(a)) >= 4 and norm(a) in n for a in answers)


def qa_item(tok, ex: dict, pool: list[tuple[int, str]], L: int, seed: int, idx: int,
            task: str) -> dict | None:
    """One QA item packed to ``L`` (module docstring), or ``None`` when its one answer
    passage does not fit. ``pool``: ``(example index, passage)`` of the whole set."""
    rng = np.random.default_rng([seed, L, idx])
    answers = [str(a) for a in ex["answers"]]
    ps = split_passages(ex["context"])
    q, pre = ex["question"], ex["answer_prefix"]

    def size(passages):
        return len(tok.encode(qa_prompt(passages, q, pre)))

    keep = [p for p in ps if holds(p, answers)]
    rest = [p for p in ps if not holds(p, answers)]
    order = list(ps)
    cap = L - ROOM
    while len(keep) > 1 and size(keep) > cap:
        keep.pop(int(rng.integers(len(keep))))
    if keep and size(keep) > cap:          # its one answer passage does not fit
        return None
    cur = [p for p in order if p in keep or p in rest]
    while size(cur) > cap:
        drop = [i for i, p in enumerate(cur) if p not in keep]
        if not drop:
            break
        cur.pop(drop[int(rng.integers(len(drop)))])
    if size(cur) > cap:
        return None
    fill = [p for j, p in pool if j != idx and not holds(p, answers)]
    now, tries, added = size(cur), 0, []
    for k in rng.permutation(len(fill)):           # fillers at random positions, while they fit
        if tries > 64 or now >= cap - 16:
            break
        p = fill[int(k)]
        cost = len(tok.encode(f"Passage {len(cur) + 1}:\n{p}\n")) + 2   # an estimate
        if now + cost <= cap - 4:
            at = int(rng.integers(len(cur) + 1))
            cur.insert(at, p)
            added.append(p)
            now += cost
            tries = 0
        else:
            tries += 1
    ids = tok.encode(qa_prompt(cur, q, pre))
    while len(ids) > cap and added:                # the estimate was short: undo the last
        cur.remove(added.pop())
        ids = tok.encode(qa_prompt(cur, q, pre))
    assert len(ids) <= cap
    return {"id": f"{task}_{L}_{idx:03d}", "task": task, "length": L, "answers": answers,
            "ids": ids, "new": NEW[task], "n_passages": len(cur),
            "n_answer_passages": sum(holds(p, answers) for p in cur)}


# ------------------------------------------------------------------------------ main
class HFTok:
    def __init__(self, path: Path = TOK) -> None:
        from transformers import AutoTokenizer

        snap = sorted((path / "snapshots").iterdir())[-1] if (path / "snapshots").exists() else path
        self.t = AutoTokenizer.from_pretrained(str(snap))

    def encode(self, text: str) -> list[int]:
        return self.t(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids) -> str:
        return self.t.decode(list(ids))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    ap.add_argument("--qa-n", type=int, default=100)
    ap.add_argument("--tasks", default="niah,hotpotqa,2wikimqa")
    a = ap.parse_args(argv)
    import pandas as pd

    tok = HFTok()
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",")
    books = None
    if "niah" in tasks:
        files = [PG19 / Path(f).name for f in (PG19 / "test_files.txt").read_text().split()]
        books = [tok.encode(f.read_text(errors="replace")) for f in files]
    for L in a.lengths:
        if "niah" in tasks:
            items = [niah_item(tok, books, L, d, k, SEEDS["niah"])
                     for d in DEPTHS for k in range(PER_DEPTH)]
            (a.out / f"niah_{L}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
            print(f"niah {L}: {len(items)} items", flush=True)
        for task in ("hotpotqa", "2wikimqa"):
            if task not in tasks:
                continue
            df = pd.read_parquet(LONGBENCH / task / "test-00000-of-00001.parquet")
            exs = [df.iloc[i].to_dict() for i in range(len(df))]
            pool = [(i, p) for i, e in enumerate(exs) for p in split_passages(e["context"])]
            items = [x for i in range(a.qa_n)
                     if (x := qa_item(tok, exs[i], pool, L, SEEDS[task], i, task)) is not None]
            (a.out / f"{task}_{L}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
            print(f"{task} {L}: {len(items)} of {a.qa_n} items", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
