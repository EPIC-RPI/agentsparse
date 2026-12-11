"""The collector's golden (model/l4c.py) and the engine's (P lane groups and the
collector) against the kernel emulator's own accumulation, at P = 2 (toy-B), 3 (toy-D),
4 (toy-B repacked for four ports by the kernel's packer) and 24 (l1b shapes from this
study's job builder: l1b has no tensors), and the refusal rule (kernel 3.9, dk_graph)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import l4  # noqa: E402
import l4_unit as U  # noqa: E402
import l4c  # noqa: E402


def _beats(ww):
    return [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]


def _engine(r, code=0, void=False, rows=None):
    run = (r["xw"], [_beats(p) for p in r["ports"]], r["layer"],
           r["stripe"] if rows is None else rows, code, void)
    return l4c.lin4_run([run])[0]


def _kernel():
    import kernel_frames as K
    if K.kernel_root() is None:
        pytest.skip("the kernel study is not beside this one")
    return K


@pytest.mark.parametrize("config,nports", [("toyB", None), ("toyD", None), ("toyB", 4)])
def test_engine_equals_the_emulator_on_its_tensors(config, nports):
    K = _kernel()
    for name in ("qkv", "o", "gu", "down", "head"):
        for layer in ((0, 1) if config == "toyB" else (1,)) if name != "head" else (0,):
            r = K.engine_run(config, name, layer, nports)
            words, status, rows = _engine(r)
            assert status == 0 and rows == r["rows"] == len(words)
            assert [la for _, la in words] == [0] * (rows - 1) + [1]
            for i, (w, _) in enumerate(words):
                f = l4c.s11_fields(w)
                assert f["row"] == i and f["acc"] == r["want"][i] and f["zero"] == 0
                assert f["matrix"] == l4.V.C.MATRIX[name]


@pytest.mark.parametrize("shape,rows,nports", [("l1b_qkv", 49, 24), ("l1b_head", 50, 24),
                                               ("toyD_down", 9, 4)])
def test_engine_at_l1b_lane_groups(shape, rows, nports):
    """24 ports (l1b): one matrix of this study's job builder (the kernel's row writer and
    RTN export) striped over every port, against the vendored arithmetic row by row."""
    r = U.engine_frames(shape, rows, seed=3, nports=nports)
    words, status, n = _engine(r)
    assert status == 0 and n == rows == len(words) and words[-1][1] == 1
    assert [l4c.s11_fields(w)["acc"] for w, _ in words] == r["want"]
    assert [l4c.s11_fields(w)["row"] for w, _ in words] == list(range(rows))


STUB = (l4c.MARK, 1)      # the one-word S11 stub: zero, marked (bit 127)


def _toy():
    return U.engine_frames("toyB_qkv", 6, seed=9)


def test_refused_void_and_stub_runs_write_one_stub_word():
    r = _toy()
    good = _engine(r)
    assert good[1] == 0 and good[2] == 6
    assert _engine(r, void=True) == ([STUB], 0, 0)          # void: stub, answers 0
    assert _engine(r, code=7) == ([STUB], 7, 0)             # refused by the decoder
    assert _engine(r, code=8) == ([STUB], 8, 0)             # its load was refused
    stub_w = dict(r, ports=[r["ports"][0], [0]])              # port 1's frame a stub
    assert _engine(stub_w) == ([STUB], 8, 0)
    bad_x = dict(r, xw=U.frame({"shape": "toyB_qkv", "rows": 6, "bad": "x_magic"})[0])
    assert _engine(bad_x) == ([STUB], 8, 0)                 # a malformed vector


def test_a_late_flag_keeps_the_frame_and_raises_status_2():
    r = _toy()
    ports = [list(p) for p in r["ports"]]
    k = l4.row_length(l4.parse_header(ports[1][0]))
    ports[1][k] ^= 1 << 80                                     # port 1's second row: magic
    words, status, rows = _engine(dict(r, ports=ports))
    assert status == 2 and rows == 6 and words[-1][1] == 1
    assert l4c.s11_fields(words[3][0])["acc"] == 0            # row 3 = port 1's row 1
    # the frame keeps its six rows and its last word carries the stub mark (kernel
    # contract 3.9 point 9; a review); a clean run's does not
    good = _engine(r)[0]
    assert [l4c.s11_fields(w)["mark"] for w, _ in words] == [0, 0, 0, 0, 0, 1]
    assert words[-1][0] == good[-1][0] | l4c.MARK and words[:3] == good[:3]
    assert not any(l4c.s11_fields(w)["mark"] for w, _ in good)


def test_back_to_back_runs_and_a_refused_run_between():
    r = _toy()
    run = lambda code=0, void=False: (r["xw"], [_beats(p) for p in r["ports"]],  # noqa
                                      r["layer"], r["stripe"], code, void)
    out = l4c.lin4_run([run(), run(void=True), run(code=7), run()])
    assert out[0] == out[3] and out[1] == ([STUB], 0, 0) and out[2] == ([STUB], 7, 0)


def test_merge_order_and_unequal_frames():
    fr = [[(10, 0), (11, 0), (12, 1)], [(20, 0), (21, 1)], [(30, 1)]]
    m = l4c.cmerge(fr, False)
    assert [w for w, *_ in m] == [10, 20, 30, 11, 21, 12]
    assert [k for _, k, *_ in m] == [0, 1, 2, 0, 1, 0] and [f for *_, f, _ in m][-1]
    assert l4c.xfork([1, 2], 3) == [[1, 2]] * 3


def test_cout_and_collect_directly():
    """The two module goldens by name: a run of two ports, one padding row, a stub."""
    row = lambda r, pad=0, flag=0: ((r << 64) | (pad << 96) | (flag << 98))  # noqa: E731
    fr = [[(row(0), 0), (row(2), 1)], [(row(1), 0), (row(3, pad=1), 1)]]
    words, status, rows = l4c.collect(fr)
    assert [l4c.s11_fields(w)["row"] for w, _ in words] == [0, 1, 2]
    assert [la for _, la in words] == [0, 0, 1] and status == 0 and rows == 3
    m = l4c.cmerge(fr, False)
    assert l4c.cout(m) == (words, 0, 3)
    assert l4c.cout(m, code=7) == (words, 7, 3)       # cout alone: the stub is cmerge's
    assert l4c.cout(l4c.cmerge(fr, True), code=7) == ([STUB], 7, 0)
    flagged = [[(row(0), 0), (row(2, flag=1), 1)], fr[1]]
    assert l4c.collect(flagged)[1] == 2
    assert l4c.collect([[(row(0, pad=1), 1)], [(row(1, pad=1), 1)]]) == ([STUB], 8, 0)


def test_engine_with_commands():
    """The decoder's golden: LOADX then RUN, a RUN in the next phase after a LOADX (OPROJ),
    a void pair, a RUN refused for its arg1 (7) and one with no LOADX before it (8: the
    state is invalid), an unknown opcode, END; the good runs equal lin4_run's, every
    command one token; END's token is the call's: its commands and its first status."""
    r = U.engine_frames("toyB_qkv", 6, seed=9)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    n = l4c.x_n(r["xw"])
    L = lambda ph, flags=0: C(1, ph, 1, flags, arg0=n)  # noqa: E731
    cmds = [L(1), C(2, 1, 1, arg1=r["stripe"]), L(1), C(2, 2, 1, arg1=r["stripe"]),
            L(3, 16), C(2, 3, 1, flags=16, arg1=r["stripe"]),
            L(3), C(2, 3, 1, arg1=0), C(2, 4, 1, arg1=r["stripe"]), C(9, 4, 1),
            C(0xFF, 15)]
    xs = [r["xw"]] * 4
    words, toks = l4c.engine(cmds, xs, [beats] * 5)
    good = _engine(r)
    assert words[:2 * len(good[0])] == good[0] * 2
    st = [(t >> 72) & 0xFF for t in toks]
    assert st == [0, 0, 0, 0, 0, 0, 0, 7, 8, 7, 7]             # END: the first nonzero, 7
    assert toks[-1] & 0xFFFF == 10 and (toks[-1] >> 80) & 0xFF == 15
    assert [(t >> 64) & 0xFF for t in toks] == [5] * 11
    assert toks[1] & l4.mask(64) == 6 and toks[5] & l4.mask(64) == 0   # rows; void: 0
    assert l4c.x_stub([l4c.STUB_X]) and not l4c.x_stub(r["xw"])


def test_end_is_per_call():
    """A review: the task is detached, so END's value is the commands
    since the previous END and its status the call's first nonzero status; a second call
    answers its own count (not twice the first's), a clean call status 0, an END straight
    after an END the value 0."""
    r = U.engine_frames("toyB_qkv", 6, seed=9)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    n = l4c.x_n(r["xw"])
    pair = [C(1, 1, 1, arg0=n), C(2, 1, 1, arg1=r["stripe"])]
    end = C(0xFF, 15)
    cmds = pair + [C(2, 2, 1, arg1=r["stripe"]), C(9, 2, 1), end] + pair + [end, end] \
        + pair * 2 + [end]
    _, toks = l4c.engine(cmds, [r["xw"]] * 4, [beats] * 5)
    ends = [(t & l4.mask(64), (t >> 72) & 0xFF) for t in toks if (t >> 80) & 0xFF == 15]
    assert ends == [(4, 8), (2, 0), (0, 0), (4, 0)]
    assert l4c.calls([(False, 0), (False, 8), (False, 7), (True, 8), (False, 0),
                      (True, 0), (True, 0)]) == [(0, 0), (1, 0), (2, 8), (3, 8), (0, 0),
                                                 (1, 0), (0, 0)]


def test_a_second_loadx_replaces_the_first():
    """A review (the kernel's ``dk_graph``): LOADX, LOADX, RUN runs on the second frame;
    LOADX, END, LOADX, RUN too; a good frame after a refused one makes the vector valid,
    a refused one after a good one invalid."""
    r = U.engine_frames("toyB_qkv", 6, seed=9)
    r2 = U.engine_frames("toyB_qkv", 6, seed=10)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    n = l4c.x_n(r["xw"])
    ld, run, end = C(1, 1, 1, arg0=n), C(2, 1, 1, arg1=r["stripe"]), C(0xFF, 15)
    assert r["xw"] != r2["xw"]
    want = _engine(r)
    words, toks = l4c.engine([ld, ld, run], [r2["xw"], r["xw"]], [beats])
    assert (words, toks[-1] & l4.mask(64)) == (want[0], want[2])
    assert [(t >> 72) & 0xFF for t in toks] == [0, 0, 0]
    words, toks = l4c.engine([ld, end, ld, run, end], [r2["xw"], r["xw"]], [beats])
    assert words == want[0] and [t & l4.mask(64) for t in toks] == [0, 1, 0, 6, 2]
    words, toks = l4c.engine([ld, ld, run], [[l4c.STUB_X], r["xw"]], [beats])
    assert words == want[0] and [(t >> 72) & 0xFF for t in toks] == [8, 0, 0]
    words, toks = l4c.engine([ld, ld, run], [r["xw"], [l4c.STUB_X]], [beats])
    assert words == [STUB] and [(t >> 72) & 0xFF for t in toks] == [0, 8, 8]


def test_a_malformed_vector_is_refused_at_its_loadx():
    """A review (3.9 rule 2: the unit that reads the bad frame reports it): a frame that
    is not a stub but is not the command's vector answers 8 on the LOADX, and the RUN
    after it 8 with a stub: one word short or long, a site above 8 bits, n = 96 with a
    matching count, a bad magic, an n that is not the command's arg0; arg0 itself out of
    range is 7. A void LOADX answers 0 whatever its frame."""
    r = U.engine_frames("toyB_qkv", 6, seed=9)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    xw = r["xw"]
    n = l4c.x_n(xw)
    n96 = (xw[0] & ~(l4.mask(32) << 64)) | (96 << 64)
    bad = {"short": xw[:-1], "long": xw + [xw[-1]], "site": [xw[0] | (1 << 56)] + xw[1:],
           "n96": [n96] + xw[1:4], "magic": [xw[0] ^ (1 << 100)] + xw[1:]}
    for name, fr in bad.items():
        a0 = 96 if name == "n96" else n
        assert l4c.xcheck(fr, a0), name
        words, toks = l4c.engine([C(1, 1, 1, arg0=a0), C(2, 1, 1, arg1=r["stripe"])],
                                 [fr], [beats])
        want = [7, 7] if name == "n96" else [8, 8]             # arg0 96: not a length
        assert [(t >> 72) & 0xFF for t in toks] == want[:1] + [8], name
        assert words == [STUB], name
    assert not l4c.xcheck(xw, n) and l4c.xcheck(xw, n + 64) and l4c.xcheck([l4c.STUB_X], n)
    for a0, st in ((n + 64, 8), (0, 7), (n + 32, 7), (l4.P["D_IN_MAX"] + 64, 7)):
        _, toks = l4c.engine([C(1, 1, 1, arg0=a0)], [xw], [])
        assert (toks[0] >> 72) & 0xFF == st, a0
    _, toks = l4c.engine([C(1, 1, 1, flags=16, arg0=0)], [bad["short"]], [])
    assert (toks[0] >> 72) & 0xFF == 0
    assert l4c.xgate([[1, 2], None, [3]]) == [(1, 0), (2, 1), (l4c.STUB_X, 1), (3, 1)]


def test_decode_streams():
    """The decoder alone: a RUN with no LOADX sends the groups one stub word and its
    descriptor carries 8; a stub LOADX's frame goes through and the RUN after it carries 8
    without a second stub; the configuration is the command's."""
    r = U.engine_frames("toyB_o", 5, seed=4)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    cmds = [C(2, 2, 1, arg1=r["stripe"]), C(1, 2, 1, arg0=64),
            C(2, 2, 1, arg1=r["stripe"])]
    d = l4c.decode(cmds, [[l4c.STUB_X]], [beats, beats])
    assert d["xg"] == [(l4c.STUB_X, 1), (l4c.STUB_X, 1)]
    assert d["desc"] == [(0, 8, 1, r["stripe"]), (0, 8, 1, r["stripe"])]
    assert [st for st, _ in d["done"]] == [8, 8]


def test_the_split_form_streams():
    """The engine as separate tasks: the decoder's one tagged stream holds the words it
    passes and a run word per RUN in command order; the broadcast gives every lane each
    word, a run word with its port; a lane's words over the session are its golden's."""
    r = U.engine_frames("toyB_qkv", 6, seed=9)
    beats = [_beats(p) for p in r["ports"]]
    C = l4c.cmd_word
    n = l4c.x_n(r["xw"])
    cmds = [C(2, 1, 1, arg1=r["stripe"]), C(1, 1, 1, arg0=n), C(1, 1, 1, arg0=n),
            C(2, 1, 3, flags=16, arg1=r["stripe"]), C(0xFF, 15), C(1, 2, 1, arg0=n)]
    d = l4c.decode(cmds, [r["xw"]] * 3, [beats] * 2)
    q = l4c.tagged(d)
    k = len(r["xw"])
    assert [bool(w & l4c.TAG_RUN) for w, _ in q] == \
        [False, True] + [False] * (2 * k) + [True, True] + [False] * k
    assert q[3 + 2 * k] == (l4c.TAG_END, 1)                   # the END command's word
    assert q[0] == (l4c.STUB_X, 1) and q[1] == (l4c.run_word(0, 8, 1, r["stripe"]), 1)
    assert q[2 + 2 * k][0] == l4c.run_word(1, 0, 3, r["stripe"])
    lanes, runs = l4c.tfork(q, 2)
    assert runs == [(0, 8, 0), (1, 0, 0), (0, 0, 1)] and lanes[0] == q
    assert lanes[1][3 + 2 * k] == (l4c.TAG_END, 1)            # no port in an end word
    assert lanes[1][1][0] == l4c.run_word(0, 8, 1, r["stripe"], port=1)
    assert [w for w, _ in lanes[1] if not w & l4c.TAG_RUN] == [w for w, _ in d["xg"]]
    for port in (0, 1):
        words = l4c.lane_words(d, [beats] * 2, port, 2)
        assert len(l4c.split_runs(words)) == 2 and all((w >> 100) & 1 for w, _ in
                                                       l4c.split_runs(words)[0])
    # the collector on the lanes' words gives the engine's S11
    per = [l4c.split_runs(l4c.lane_words(d, [beats] * 2, p, 2)) for p in (0, 1)]
    s11 = [w for i, (void, code, *_ ) in enumerate(d["desc"])
           for w in l4c.collect([per[0][i], per[1][i]], code, bool(void))[0]]
    assert s11 == d["s11"]
    assert l4c.tcoll(runs, [[per[0][i], per[1][i]] for i in range(2)]) == \
        (d["s11"], d["done"], [2])


def test_owed():
    ev = [(1, 0), (1, 0), (0, 1), (1, 1), (0, 1), (0, 0), (1, 0), (0, 1)]
    assert l4c.owed(ev) == [False, True, True, True, True, False, False, True]
