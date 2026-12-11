"""The confirmation's scorer and item builder on tiny items (no model, no tokenizer download:
a whitespace tokenizer stands in for Llama's). ``pytest lc`` in any environment with NumPy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import items as IT  # noqa: E402
import score as S  # noqa: E402


class WordTok:
    """Words are tokens; ``decode`` joins them with spaces (enough for the builders, which
    only count, cut and re-encode)."""

    def __init__(self):
        self.vocab, self.inv = {}, []

    def encode(self, text):
        out = []
        for w in text.split(" "):
            if w not in self.vocab:
                self.vocab[w] = len(self.inv)
                self.inv.append(w)
            out.append(self.vocab[w])
        return out

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids)


def test_niah_exact_match():
    assert S.niah_em(" 1234567.", 1234567) == 1
    assert S.niah_em("The number is 12345678.", 1234567) == 0          # the first run of >= 7
    assert S.niah_em("no 123456 then 7654321", 7654321) == 1           # 6 digits do not count
    assert S.niah_em("7654321 or 1234567", 1234567) == 0               # only the first run
    assert S.niah_em("none", 1234567) == 0


def test_qa_f1_is_longbench_s():
    assert S.normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert S.qa_f1("Miller v. California", ["Miller v. California"]) == 1.0
    assert S.qa_f1("the answer is Paris", ["Paris"]) == 2 * (1 / 3) * 1 / (1 / 3 + 1)
    assert S.qa_f1("London", ["Paris", "London"]) == 1.0
    assert S.qa_f1("", ["Paris"]) == 0.0


def test_cut_and_verdict():
    assert S.cut([5, 6, 128009, 7]) == [5, 6]
    assert S.verdict(np.zeros(50)) == "keeps"
    assert S.verdict(-np.ones(50)) == "loses"
    rng = np.random.default_rng(0)
    assert S.verdict(rng.normal(-0.04, 0.5, 40)) == "unresolved"
    lo, hi = S.boot(np.array([0.0, 1.0] * 50))
    assert lo < 0.5 < hi


def test_insert_needles_after_sentence_ends():
    hay = "One. Two. Three. Four. Five."
    out = IT.insert_needles(hay, [(0.0, "X."), (0.5, "Y."), (1.0, "Z.")])
    assert out.startswith("One. X.") and "Y." in out and out.endswith("Five. Z.")
    assert out.replace(" X.", "").replace(" Y.", "").replace(" Z.", "") == hay


def test_niah_item_fits_and_holds_its_needles():
    tok = WordTok()
    books = [tok.encode(" ".join(f"word{i % 97}." for i in range(3000)))]
    it = IT.niah_item(tok, books, 1024, 0.5, 3, 7)
    text = tok.decode(it["ids"])
    assert len(it["ids"]) <= 1024 - IT.ROOM and len(it["ids"]) > 1024 - IT.ROOM - 40
    assert text.count("special magic numbers for") == 4          # the four needles
    assert f"for {it['key']} is: {it['value']}." in text
    assert text.endswith(IT.NIAH_A.format(key=it["key"]))
    again = IT.niah_item(tok, books, 1024, 0.5, 3, 7)
    assert again["ids"] == it["ids"]                             # seeded


def _ex(i, answer, n=4, words=60):
    ps = [f"Title{i}_{k}\n" + " ".join(f"w{i}_{k}_{j}" for j in range(words)) for k in range(n)]
    ps[1] = ps[1] + f" {answer} "
    ctx = IT.QA_HEAD + "\n".join(f"Passage {k + 1}:\n{p}" for k, p in enumerate(ps)) + IT.QA_TAIL
    return {"context": ctx, "question": f"Question: q{i}?\n", "answer_prefix": "Answer:",
            "answers": [answer]}


def test_qa_packing():
    tok = WordTok()
    exs = [_ex(i, f"Answer{i}xyz") for i in range(30)]
    pool = [(i, p) for i, e in enumerate(exs) for p in IT.split_passages(e["context"])]
    assert len(IT.split_passages(exs[0]["context"])) == 4
    big = IT.qa_item(tok, exs[0], pool, 2048, 1, 0, "hotpotqa")       # filled from others
    text = tok.decode(big["ids"])
    assert len(big["ids"]) <= 2048 - IT.ROOM and big["n_passages"] > 4
    assert "Answer0xyz" in text and big["n_answer_passages"] == 1
    assert text.count("Answer0xyz") == 1                       # fillers hold none of its answers
    small = IT.qa_item(tok, exs[0], pool, 256, 1, 0, "hotpotqa")      # others dropped
    assert small is not None and small["n_answer_passages"] == 1
    assert len(small["ids"]) <= 256 - IT.ROOM
    assert IT.qa_item(tok, exs[0], pool, 64, 1, 0, "hotpotqa") is None  # the answer passage alone does not fit
    yn = _ex(40, "yes")                                               # no answer passage: kept
    item = IT.qa_item(tok, yn, pool, 256, 1, 40, "hotpotqa")
    assert item is not None and item["n_answer_passages"] == 0
