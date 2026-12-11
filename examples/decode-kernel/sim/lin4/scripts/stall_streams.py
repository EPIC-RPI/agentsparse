"""Stream files for ``asp harness stall`` on the engine's exported tasks: the joined engine
(``l4_eng``, detached) or one task of the split form (``l4_tdec``, ``l4_tfork``,
``l4_tlane``, ``l4_tcoll``: called tasks, one call per kernel call, ended by END). The
words are the engine bench's session (``tb/l4c_tb.py::session``: a token's commands in the
kernel's order, what only a defect sends, void commands on stubs, and four ENDs): each
task's input words and the words its golden expects (``model/l4c.py``), one hex word a line
in the wrap's layout (``wrap.json``: the payload ports in the header's order, little end
first, ``last`` where the stream has one).

    python scripts/stall_streams.py OUT_DIR [UNIT [LANE [SESSIONS]]]

prints the harness arguments. For ``l4_eng`` one file a stream holds the whole session (a
detached task has no calls: END's token is per call, so the same files serve every batch
of ``--calls N``). For a split task the session is cut at its ENDs into four calls, a file
per stream per call (``--stream NAME=FILE`` once per call, ``--calls 4 * SESSIONS``): the
second call is a LOADX and an END, the fourth an END alone, and the vector a call leaves
is the next call's, so the calls show state kept with no reset. The lane count is
``model/config.py``'s ``NP``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tb"))
sys.path.insert(0, str(ROOT / "model"))


def cut(items: list, counts: list[int]) -> list[list]:
    """``items`` cut into consecutive pieces of ``counts`` items."""
    out, k = [], 0
    for n in counts:
        out.append(items[k:k + n])
        k += n
    assert k == len(items), (k, len(items))
    return out


def at_last(items: list[tuple[int, int]], frames: list[int]) -> list[int]:
    """How many of ``items`` (word, last) make up each consecutive group of ``frames``
    frames."""
    out, k = [], 0
    for n in frames:
        start = k
        while n:
            n -= items[k][1]
            k += 1
        out.append(k - start)
    return out


def streams(unit: str, lane: int) -> tuple[dict[str, tuple[list[int], int]], dict[str, list[int]]]:
    """``{stream: (words, width)}`` of one session for ``unit`` and, per stream, the words
    of each of the session's calls (a call ends with its END)."""
    import l4c_tb as T
    P, l4c = T.P, T.l4c
    n = P["NP"]
    bw, ow, lw, st = P["BEAT_W"], P["OUT_W"], P["LX_W"], P["ST_W"]
    cmds, xs, ws = T.session(n)
    d = l4c.decode(cmds, xs, ws)
    framed = lambda items, w: [v | (la << w) for v, la in items]  # noqa: E731
    xi = [(w, int(i == len(f) - 1)) for f in xs for i, w in enumerate(f)]
    q = l4c.tagged(d)
    lanes, runs = l4c.tfork(q, n)
    done = [s | (rows << st) for s, rows in d["done"]]
    rows = [l4c.lane_words(d, ws, k, n) for k in range(n)]
    wk = [[b for run in ws for b in run[k]] for k in range(n)]
    # per call: commands, LOADX frames, RUNs, tagged words, the collector's words
    calls, cur = [], []
    for c in cmds:
        cur.append(c)
        if c & 0xFF == 0xFF:
            calls.append(cur)
            cur = []
    assert not cur, "the session ends with END"
    n_cmd = [len(c) for c in calls]
    n_ld = [sum(1 for c in call if c & 0xFF == 1) for call in calls]
    n_run = [sum(1 for c in call if c & 0xFF == 2) for call in calls]
    n_q, k = [], 0
    for i, (w, _) in enumerate(q):
        if w == l4c.TAG_END:
            n_q.append(i + 1 - k)
            k = i + 1
    n_cr = [r + 1 for r in n_run]
    # a RUN with no vector held makes the decoder send one stub word that d_quant did not
    x_cnt = at_last(xi, n_ld)
    if unit == "l4_eng":
        out = {"c": (cmds, P["TOK_W"]), "x": (framed(xi, bw), bw + 1)}
        out.update({f"wb_{k}": (framed(wk[k], bw), bw + 1) for k in range(n)})
        out.update(t=(d["tokens"], P["TOK_W"]), o=(framed(d["s11"], ow), ow + 1))
        return out, {}
    if unit == "l4_tdec":
        out = {"c": (cmds, P["TOK_W"]), "x": (framed(xi, bw), bw + 1),
               "d": (done, P["DONE_W"]), "t": (d["tokens"], P["TOK_W"]),
               "q": (framed(q, lw), lw + 1)}
        per = {"c": n_cmd, "x": x_cnt, "d": n_run, "t": n_cmd, "q": n_q}
    elif unit == "l4_tfork":
        out = {"q": (framed(q, lw), lw + 1)}
        out.update({f"lx_{k}": (framed(lanes[k], lw), lw + 1) for k in range(n)})
        out["cr"] = ([void | (code << 1) | (end << (st + 1)) for void, code, end in runs],
                     st + 2)
        per = {name: n_q for name in out}
        per["cr"] = n_cr
    elif unit == "l4_tlane":
        out = {"lx": (framed(lanes[lane], lw), lw + 1), "w": (framed(wk[lane], bw), bw + 1),
               "o": (framed(rows[lane], ow), ow + 1)}
        per = {"lx": n_q, "w": at_last(wk[lane], n_run), "o": at_last(rows[lane], n_run)}
    elif unit == "l4_tcoll":
        out = {"r": ([void | (code << 1) | (end << (st + 1)) for void, code, end in runs],
                     st + 2)}
        out.update({f"l_{k}": (framed(rows[k], ow), ow + 1) for k in range(n)})
        out.update(o=(framed(d["s11"], ow), ow + 1), d=(done, P["DONE_W"]))
        per = {"r": n_cr, "o": at_last(d["s11"], n_run), "d": n_run}
        per.update({f"l_{k}": at_last(rows[k], n_run) for k in range(n)})
    else:
        raise SystemExit(f"no streams for {unit}")
    return out, per


def main(out: Path, unit: str, lane: int, sessions: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    whole, per = streams(unit, lane)
    args = []

    def put(name, words, width):
        digits = -(-width // 4)
        (out / f"{name}.hex").write_text("".join(f"{w:0{digits}x}\n" for w in words))
        return f"--stream {name.split('.')[0]}={out / (name + '.hex')}"

    if not per:
        args = [put(name, words, width) for name, (words, width) in whole.items()]
    else:
        ncalls = len(next(iter(per.values())))
        for name, (words, width) in whole.items():
            pieces = cut(words, per[name])
            for _ in range(sessions):
                args += [put(f"{name}.call{i + 1}", pieces[i], width) for i in range(ncalls)]
        args.append(f"--calls {ncalls * sessions}")
    print(" ".join(args))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "l4_eng",
         int(sys.argv[3]) if len(sys.argv) > 3 else 0,
         int(sys.argv[4]) if len(sys.argv) > 4 else 2)
