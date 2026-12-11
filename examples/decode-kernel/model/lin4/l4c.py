"""Golden model of the linear engine's row collector and its activation fork (kernel
contract 1.2: ``lin4`` is ``P`` lane groups and a row collector; 2.2: ``xq`` is broadcast
to the ``P`` groups; 3.2: S11a ``lane_k`` in, S11 ``acc`` out; 3.9 and
``model/dk_graph.py`` of the kernel study: the frames a command moves whatever its status).

One function per module, then the compositions:

- :func:`xfork`: the activation broadcast (the library's ``stream_fork`` in ``l4_lin``),
  one activation frame to every lane group;
- :func:`cmerge`: ``l4_cmerge``, the ``P`` lane frames of one run merged into row order
  (port ``k``'s ``i``-th row is row ``k + i P``), and the run's stub decision taken from its
  descriptor and the ``P`` first words;
- :func:`cout`: ``l4_cout``, the S11 frame of a run (padding rows dropped, flags stripped,
  ``last`` on the final real row; one stub word when the run is a stub), its status and its
  real rows;
- :func:`collect`: ``l4_coll``, the collector (``cmerge`` then ``cout``);
- :func:`lin4_run`: ``l4_lin``, ``P`` lane groups (``l4.lane_session`` per port) and the
  collector: the engine's S11 frame of a RUN.

**A run's descriptor** ``(code, void)`` comes from the engine's command decoder: ``void``
(the command's VOID flag) or ``code != 0`` (the decoder refused the command, 7, or the
activation load it reads was refused, 8) make the run a stub. The run is also a stub when
any lane's first word says its input was: ``x_err`` (a malformed or stub ``xq`` frame) or
``last`` with ``hdr_err`` on the first word (a stub weight frame: one word). A stub run
still reads every lane frame to ``last`` and writes one S11 word with ``last`` and value 0
(``dk_graph`` rule 1). Its status: 0 when void, else ``code``, else 8. A run that is not a
stub streams its rows; a flag on any later word (``hdr_err``, ``frm_err``, ``x_err``,
``cnt_err``) makes its status 2 (rule 2: the status is raised after the first output, the
frame is not shortened) and its last word carries the stub mark, bit 127 (3.9 point 9: a
frame whose last word is marked is a stub whatever its length, so ``d_rscale`` does no work
with it). Every one-word stub is the marked word too (zero with bit 127). A non-stub run whose every row is padding writes one stub word,
status 8. ``rows``: the real rows written (0 for a stub)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l4  # noqa: E402

P = l4.P

PAD_BIT, HDR_BIT, FRM_BIT, X_BIT, CNT_BIT = 96, 98, 99, 100, 101
FLAGS = (1 << HDR_BIT) | (1 << FRM_BIT) | (1 << X_BIT) | (1 << CNT_BIT)
S11_MASK = (1 << 96) - 1                 # [95:0] of a lane word: acc, e, matrix, row
MARK = 1 << 127                          # S11's stub mark (kernel contract 3.9 point 9)
STUB_WORD = MARK                         # a one-word stub: zero, marked


def xfork(items: list[Any], n: int) -> list[list[Any]]:
    """The broadcast ``l4_lin`` makes with ``stream_fork``: every item, in order, to each of
    the ``n`` outputs."""
    return [list(items) for _ in range(n)]


def head_bad(word: int, last: int) -> bool:
    """A lane's first word of a run says its input was a stub: ``x_err``, or a one-word
    weight frame (``last`` with ``hdr_err``)."""
    return bool((word >> X_BIT) & 1) or bool(last and (word >> HDR_BIT) & 1)


def cmerge(frames: list[list[tuple[int, int]]], stub_in: bool
           ) -> list[tuple[int, int, bool, bool]]:
    """Golden of ``l4_cmerge``: the run's words ``(word, port, fin, stub)`` in row order:
    round robin over the ports, a port that has given its ``last`` skipped; ``fin`` on the
    run's final word; ``stub`` the run's decision: ``stub_in`` (the descriptor's) or a bad
    first word on any port."""
    stub = stub_in or any(head_bad(*f[0]) for f in frames)
    pos = [0] * len(frames)
    out: list[tuple[int, int, bool, bool]] = []
    total = sum(len(f) for f in frames)
    while len(out) < total:
        for k, f in enumerate(frames):
            if pos[k] < len(f):
                out.append((f[pos[k]][0], k, len(out) + 1 == total, stub))
                pos[k] += 1
    return out


def cout(merged: list[tuple[int, int, bool, bool]], code: int = 0, void: bool = False
         ) -> tuple[list[tuple[int, int]], int, int]:
    """Golden of ``l4_cout``: ``(S11 words (word, last), status, rows)`` of one run."""
    stub = merged[0][3] if merged else True
    flagged = any(w & FLAGS for w, *_ in merged)
    real = [] if stub else [w & S11_MASK for w, *_ in merged if not (w >> PAD_BIT) & 1]
    # the status in the order the module decides it: void, the descriptor's code, a stub
    # (or no real row), a flag (kernel 3.9 precedence 7, 8, 2)
    status = 0 if void else code if code else 8 if not real else 2 if flagged else 0
    if not real:
        return [(STUB_WORD, 1)], status, 0
    # a row error found after rows were written (status 2): the frame keeps its length and
    # its last word carries the stub mark, so the consumer treats the frame as a stub
    words = [(w, 0) for w in real[:-1]] + [(real[-1] | (MARK if flagged else 0), 1)]
    return words, status, len(real)


def collect(frames: list[list[tuple[int, int]]], code: int = 0, void: bool = False
            ) -> tuple[list[tuple[int, int]], int, int]:
    """Golden of ``l4_coll``: one run's lane frames to its S11 frame, status and rows."""
    return cout(cmerge(frames, void or code != 0), code, void)


def split_runs(words: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """A lane's word sequence cut into its runs' frames at ``last``."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w[1]:
            out.append(cur)
            cur = []
    return out


def lin4_run(runs: list[tuple[list[int], list[list[tuple[int, int]]], int, int | None,
                              int, bool]]) -> list[tuple[list[tuple[int, int]], int, int]]:
    """Golden of ``l4_lin``: per run ``(xq words, per port weight beats (word, last),
    layer, rows a port or None, code, void)`` the engine's ``(S11 words, status, rows)``.
    Each port's lane group is ``l4.lane_session`` with ``cfg_port = k`` and ``cfg_nports``
    the port count; every run's frames are read to ``last`` (one weight frame per port).
    An entry whose weight frames are ``None`` is a vector loaded and replaced before any
    run (``l4.lane_session``): it has no result."""
    real = [r for r in runs if r[1] is not None]
    nports = len(real[0][1])
    lane_out = []
    for k in range(nports):
        sess = [(xw, None if ports is None else
                 l4.RunCfg(port=k, nports=nports, layer=ly, rows=rows))
                for xw, ports, ly, rows, _, _ in runs]
        beats = [b for _, ports, *_ in real for b in ports[k]]
        lane_out.append(split_runs(l4.lane_session(sess, beats)))
    return [collect([lane_out[k][r] for k in range(nports)], code, void)
            for r, (_, _, _, _, code, void) in enumerate(real)]


def s11_fields(word: int) -> dict[str, int]:
    """The fields of an S11 word (contract 3.2)."""
    return {"acc": l4.sext(word & l4.MASK48, 48), "e": (word >> 48) & 0xFF,
            "matrix": (word >> 56) & 0xFF, "row": (word >> 64) & l4.mask(32),
            "zero": (word >> 96) & l4.mask(31), "mark": word >> 127}


# .. the command decoder and the engine with it (kernel contract 2.3, 3.2 S1/S2) ..........

UNIT_LIN4 = 5                          # contract 2.3 unit id
OP_LOADX, OP_RUN, OP_END = 1, 2, 0xFF
FLAG_VOID = 1 << 4
PHASE_END = 15
STUB_X = (l4.MAGIC_X << 96)            # an S8 stub: a header with n = 0 (and last)
ST_CMD, ST_FRM = 7, 8                  # 3.9: a command the unit refuses; a framing error
TAG_RUN = 1 << P["BEAT_W"]             # bit BEAT_W of a tagged word: not an activation word
TAG_END = TAG_RUN | (1 << (P["BEAT_W"] - 1))   # a tagged word with bit BEAT_W - 1: end of call


def cmd_word(op: int, phase: int = 0, layer: int = 0, flags: int = 0, step: int = 0,
             arg0: int = 0, arg1: int = 0) -> int:
    """An S1 command word (contract 3.2)."""
    return (op | (phase << 8) | (layer << 16) | (flags << 24) | (step << 32) | (arg0 << 64)
            | (arg1 << 96))


def token(value: int, status: int, phase: int, layer: int) -> int:
    """An S2 done token of lin4 (contract 3.2): value, unit 5, status, phase, layer."""
    return ((value & l4.mask(64)) | (UNIT_LIN4 << 64) | (status << 72) | (phase << 80)
            | (layer << 88))


def x_stub(frame: list[int]) -> bool:
    """An activation frame that is a stub: one word, or a header with n = 0."""
    return len(frame) == 1 or ((frame[0] >> 64) & l4.mask(32)) == 0


def x_n(frame: list[int]) -> int:
    """The ``n`` field of an activation frame's header (S8 ``[95:64]``)."""
    return (frame[0] >> 64) & l4.mask(32)


def n_ok(n: int) -> bool:
    """A vector length lin4 takes (kernel contract 2.3): a positive multiple of 64, at most
    ``D_IN_MAX``."""
    return n != 0 and n % l4.lanes() == 0 and n <= P["D_IN_MAX"]


def xcheck(frame: list[int], n_exp: int) -> bool:
    """Golden of ``l4_xchk``: True when the activation frame of a ``LOADX`` is not the
    vector its command names (status 8): a stub (one word, or ``n = 0``), a malformed
    frame by the lane groups' own rule (``l4.parse_x``'s ``x_err``, contract U7: magic,
    ``n``, the count of code words, the site's high byte), or an ``n`` that is not the
    command's arg0 (3.9: the frame disagrees with the command's count)."""
    x = l4.parse_x(frame)
    return bool(x["x_err"]) or x["n"] != n_exp


def xgate(ops: list[list[int] | None]) -> list[tuple[int, int]]:
    """Golden of ``l4_xgate``: the words ``(word, last)`` handed to the lane groups: per
    entry one activation frame passed whole (a ``LOADX``), or for ``None`` the one stub
    word the decoder sends for a ``RUN`` with no vector held."""
    out: list[tuple[int, int]] = []
    for fr in ops:
        if fr is None:
            out.append((STUB_X, 1))
        else:
            out += [(w, int(i == len(fr) - 1)) for i, w in enumerate(fr)]
    return out


def calls(toks: list[tuple[bool, int]]) -> list[tuple[int, int]]:
    """Golden of ``l4_calls``: per token sent ``(is END, status)`` the pair ``(count,
    first)`` the module shows when that token's command is taken: the tokens sent since
    the previous END (the call's commands, END not counted) and the first nonzero status
    among them (0 if none). An END token clears both: the task is detached and never
    reset between kernel calls, so the call's counters end at END (kernel contract 2.3)."""
    out, count, first = [], 0, 0
    for is_end, status in toks:
        out.append((count, first))
        if is_end:
            count, first = 0, 0
        else:
            count += 1
            first = first or status
    return out


def engine(cmds: list[int], xframes: list[list[int]],
           wframes: list[list[list[tuple[int, int]]]]
           ) -> tuple[list[tuple[int, int]], list[int]]:
    """Golden of ``l4_eng``: the S11 words and the S2 tokens (:func:`decode`)."""
    d = decode(cmds, xframes, wframes)
    return d["s11"], d["tokens"]


def decode(cmds: list[int], xframes: list[list[int]],
           wframes: list[list[list[tuple[int, int]]]]) -> dict[str, list]:
    """Golden of ``l4_cmd`` (and with ``l4_lin``, of ``l4_eng``): the S1 command words in
    order, the activation frames ``d_quant`` writes (one a LOADX, in order) and per RUN the
    ``NP`` weight frames; the S11 words and the S2 tokens. The behaviour on commands is the
    kernel study's (``model/dk_graph.py``, contract 2.3 and 3.9 at f24a86d):

    - LOADX reads exactly one activation frame whatever its status (3.9 rule 1), arg0 the
      vector's length. Its token: 0 when void; 7 when arg0 is not a length lin4 takes
      (:func:`n_ok`); 8 when the frame is not that vector (:func:`xcheck`: a stub, a
      malformed frame, another length); else 0. The frame replaces any vector held (a
      second LOADX before a RUN replaces the first); the vector is valid only after a
      LOADX that answered 0 and was not void (rule 4).
    - RUN: layer from the command, rows a port from arg1; refused, 7, when arg1 is 0 or
      does not fit ``ROWS_W``; 8 when no valid vector is held (after reset, after a void or
      refused LOADX, and after a RUN: one RUN uses a LOADX); with no vector held at all the
      decoder sends the groups a stub vector, as they must load one to read their weight
      frames; void from the VOID flag; its token carries the collector's status and real
      rows.
    - END: one token, phase 15, layer 0, value = the commands answered since the previous
      END (END not counted), status = the first nonzero status among their tokens (0 if
      none); both start again at END (:func:`calls`). END changes nothing else: a vector
      held stays held, so ``LOADX, END, LOADX, RUN`` runs on the second frame.
    - any other opcode: a token with status 7; nothing read or written (3.9 rule 8).

    Returns the S11 words, the tokens, the words the decoder passes to the groups (``xg``),
    the RUN descriptors with their configuration ``(void, code, layer, rows a port)``, the
    collector's done words ``(status, rows)``, the decoder task's one tagged stream
    (``q``, :func:`tagged`) and what every lane group loads and runs
    (``lane_sess``: ``(frame, layer, rows)``, layer ``None`` for a frame replaced
    before any run)."""
    words, toks, xg, desc, dws, q, sess = [], [], [], [], [], [], []
    xi, ri, done, first = 0, 0, 0, 0
    pending: list[list[int]] = []          # frames loaded since the last RUN
    vec_ok = False

    def answer(value: int, status: int, phase: int, layer: int) -> None:
        nonlocal done, first
        done, first = done + 1, first or status
        toks.append(token(value, status, phase, layer))

    for c in cmds:
        op, phase, layer = c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF
        void = bool((c >> 24) & FLAG_VOID)
        arg0, arg1 = (c >> 64) & l4.mask(32), (c >> 96) & l4.mask(32)
        if op == OP_END:
            toks.append(token(done, first, PHASE_END, 0))
            q.append((TAG_END, 1))
            done, first = 0, 0
        elif op == OP_LOADX:
            fr = xframes[xi]
            xi += 1
            xg += xgate([fr])
            q += xgate([fr])
            status = (0 if void else ST_CMD if not n_ok(arg0) else
                      ST_FRM if xcheck(fr, arg0) else 0)
            pending.append(fr)
            vec_ok = not void and status == 0
            answer(0, status, phase, layer)
        elif op == OP_RUN:
            # 7 (a count out of range) before 8 (no valid vector)
            code = (ST_CMD if (arg1 == 0 or arg1 >> P["ROWS_W"]) else
                    0 if vec_ok else ST_FRM)
            if not pending:
                xg += xgate([None])                    # the groups load a stub vector
                q += xgate([None])
                pending = [[STUB_X]]
            rows = arg1 & l4.mask(P["ROWS_W"])
            runs = [(fr, None, 0, None, 0, False) for fr in pending[:-1]]
            runs.append((pending[-1], wframes[ri], layer, rows, code, void))
            ri += 1
            q.append((run_word(void, code, layer, rows), 1))
            sess += [(fr, None, None) for fr in pending[:-1]] + [(pending[-1], layer, rows)]
            pending, vec_ok = [], False
            out = lin4_run(runs)[-1]
            words += out[0]
            desc.append((int(void), code, layer & l4.mask(P["LAYER_W"]), rows))
            dws.append((out[1], out[2]))
            answer(out[2], out[1], phase, layer)
        else:
            answer(0, ST_CMD, phase, layer)
    return {"s11": words, "tokens": toks, "xg": xg, "desc": desc, "done": dws,
            "q": q, "lane_sess": sess}


# .. the engine as separate tasks (decoder, broadcast, lane groups, collector) .............



def run_word(void: int, code: int, layer: int, rows: int, port: int = 0) -> int:
    """A run word of the tagged stream (``l4_tdec``; ``l4_tfork`` writes the port):
    ``[0]`` void, then code (``ST_W``), layer (``LAYER_W``), rows (``ROWS_W``), port
    (``PORT_W``), and the tag at bit ``BEAT_W``."""
    lsb, w = 1, int(bool(void))
    for v, bits in ((code, P["ST_W"]), (layer, P["LAYER_W"]), (rows, P["ROWS_W"]),
                    (port, P["PORT_W"])):
        w |= (v & l4.mask(bits)) << lsb
        lsb += bits
    return w | TAG_RUN


def tagged(d: dict[str, list]) -> list[tuple[int, int]]:
    """Golden of ``l4_tdec``: the decoder task's one output stream, from :func:`decode`'s
    result: in command order the activation words it passes (a LOADX's frame, or the stub
    word of a RUN with no vector held), a run word for each RUN and an end-of-call word
    for each END (``TAG_END``: the tasks after the decoder end their call at it)."""
    return list(d["q"])


def tfork(words: list[tuple[int, int]], nports: int
          ) -> tuple[list[list[tuple[int, int]]], list[tuple[int, int, int]]]:
    """Golden of ``l4_tfork``: every tagged word to each of the ``nports`` lane groups, a
    run word with the group's port index written into it; and for the collector
    ``(void, code, end)`` per run word and per end-of-call word (``(0, 0, 1)``)."""
    shift = 1 + P["ST_W"] + P["LAYER_W"] + P["ROWS_W"]
    is_run = lambda w: w & TAG_RUN and not w & (TAG_END ^ TAG_RUN)  # noqa: E731
    lanes = [[((w | (k << shift)) if is_run(w) else w, la) for w, la in words]
             for k in range(nports)]
    runs = [(0, 0, 1) if w == TAG_END else (w & 1, (w >> 1) & l4.mask(P["ST_W"]), 0)
            for w, _ in words if w & TAG_RUN]
    return lanes, runs


def tcoll(crs: list[tuple[int, int, int]], frames: list[list[list[tuple[int, int]]]]
          ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[int]]:
    """Golden of ``l4_tcoll`` (the collector as a task): the broadcast's words to it
    ``(void, code, end)`` and per run the ``NP`` lane frames; the S11 words, the done words
    ``(status, rows)`` (:func:`collect` per run) and, per end-of-call word, how many done
    words precede the task's ``done`` (it ends its call only when every run before it has
    answered)."""
    s11, dws, ends, r = [], [], [], 0
    for void, code, end in crs:
        if end:
            ends.append(len(dws))
            continue
        words, status, rows = collect(frames[r], code, bool(void))
        r += 1
        s11 += words
        dws.append((status, rows))
    return s11, dws, ends


def lane_words(d: dict[str, list], wframes: list[list[list[tuple[int, int]]]], port: int,
               nports: int) -> list[tuple[int, int]]:
    """What lane group ``port`` writes over a decoded session (:func:`decode`'s result
    and the weight frames per RUN): ``l4.lane_session`` on what it loads and runs."""
    sess = [(fr, None if layer is None else
             l4.RunCfg(port=port, nports=nports, layer=layer, rows=rows))
            for fr, layer, rows in d["lane_sess"]]
    return l4.lane_session(sess, [b for run in wframes for b in run[port]])


def owed(events: list[tuple[bool, bool]]) -> list[bool]:
    """Golden of ``l4_owed``: per cycle ``(inc, dec)`` whether anything is outstanding at
    the start of that cycle (the count of grants not yet ended is not 0)."""
    out, count = [], 0
    for inc, dec in events:
        out.append(count != 0)
        count += int(bool(inc)) - int(bool(dec))
    return out
