"""Cross-test of the imported reference (model/spa_ref.py: the injector's spa_frame and
spa_core, pinned) against this study's own phase-1 integers (model/spa.py, written from
the contract independently): whole frames recomputed element by element, and the pin."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import spa
import spa_ref
from config import PARAMS
from op_spa import PRM, frame_desc, random_queries

D, T = PARAMS["D"], PARAMS["T"]
P1 = spa.params(FY=8, EXP_W=PRM.exp_w, EXP_F=PRM.exp_f)


def test_pinned_files_are_the_ones_loaded():
    from pathlib import Path

    for mod in (spa_ref.core, spa_ref.frame):
        path = Path(mod.__file__)
        want = spa_ref.PINNED[path.name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want, path
    assert spa_ref.frame.__name__ == "tmi_studies.units.spa_frame"
    assert spa_ref.frame.level_value is spa_ref.core.level_value


def _independent(img_args, desc, q, selected):
    """acc, den of one frame from model/spa.py alone: the stored bytes of every element
    (spa.level_code / stored_byte), its slices, the read at the page's bits
    (spa.level_reconstruct / reconstruct) and the online accumulate."""
    k, v, sv, pages = img_args
    rp = spa.SIGNMAG if desc.repr == "signmag" else spa.TWOS
    entries = []

    def entry(tok, kb, vb, lo=None, hi=None):
        ks, vs = [], []
        for t in tok:
            if lo is None:
                kk = [spa.reconstruct(spa.slices(int(k[t, c]), rp), kb, rp,
                                      PARAMS["PAD_PCT"], 0) for c in range(D)]
            else:
                kk = [spa.level_reconstruct(spa.code_slices(spa.level_code(int(k[t, c]),
                                                                           lo[c], hi[c])),
                                            kb, lo[c], hi[c], PARAMS["PAD_PCT"])
                      for c in range(D)]
            vv = [spa.reconstruct(spa.slices(int(v[t, c]), rp), vb, rp, PARAMS["PAD_PCT"], 0)
                  for c in range(D)]
            ks.append(kk)
            vs.append(vv)
        return ks, vs, [int(sv[t]) for t in tok]

    if desc.sink:
        tok = list(range(T))
        ks = [[int(x) for x in k[t]] for t in tok]
        vs = [[int(x) for x in v[t]] for t in tok]
        entries.append((ks, vs, [int(sv[t]) for t in tok]))
    for p, kb, vb in selected:
        tok = [int(t) for t in pages[p]]
        if desc.levels:
            lo = [int(min(k[t, c] for t in tok)) for c in range(D)]
            hi = [int(max(k[t, c] for t in tok)) for c in range(D)]
            entries.append(entry(tok, kb, vb, lo, hi))
        else:
            entries.append(entry(tok, kb, vb))
    b = pages.size
    for j in range(-(-desc.n_tail // T)):
        tok = list(range(b + j * T, b + min(desc.n_tail, (j + 1) * T)))
        entries.append(([[int(x) for x in k[t]] for t in tok],
                        [[int(x) for x in v[t]] for t in tok], [int(sv[t]) for t in tok]))
    accs, dens = [], []
    for g in range(desc.g):
        ent = [[(sum(q[g][c] * kk[c] for c in range(D)), s, vv)
                for kk, vv, s in zip(ks, vs, ss, strict=True)] for ks, vs, ss in entries]
        a, dn = spa.accumulate(ent, desc.kappa_q, desc.kf, spa.ONLINE, P1)
        accs.append(a)
        dens.append(dn)
    return np.array(accs, dtype=np.int64), np.array(dens, dtype=np.int64)


@pytest.mark.parametrize("seed,levels,repr_,tiers,n_tail", [
    (1, True, "signmag", ((8, 8, 1), (4, 2, 2)), 20),
    (2, False, "signmag", ((6, 6, 2), (2, 4, 1)), 5),
    (3, False, "twos", ((4, 4, 3),), 0),
    (4, True, "signmag", ((2, 2, 4),), 16),
])
def test_attend_frame_equals_the_studys_own_integers(seed, levels, repr_, tiers, n_tail):
    rng = np.random.default_rng(seed)
    n_pages = 6
    s = n_pages * T + 20
    k = rng.integers(-127, 128, (s, D))
    v = rng.integers(-127, 128, (s, D))
    sv = rng.integers(1, 65536, s)
    order = np.concatenate([np.arange(T), T + rng.permutation(n_pages * T - T)])
    pages = order.reshape(n_pages, T)
    cent = rng.integers(-127, 128, (n_pages, D))
    img = spa_ref.frame.write_kv_image(k, v, sv, pages, cent, boundary=n_pages * T,
                                       levels=levels, repr=repr_, params=PRM)
    desc = frame_desc(img, n_tail, tiers, g=2)
    q = random_queries(rng, 2)
    r = spa_ref.frame.attend_frame(desc, q, img)
    # the selection, independently: descending score, ties to the lower page
    sc = [int(sum(int(q[:, c].sum()) * int(cent[p, c]) for c in range(D)))
          for p in range(1, n_pages)]
    order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
    want_sel, lo_ = [], 0
    rank = {i: r_ for r_, i in enumerate(order)}
    for i in range(len(sc)):
        lo_ = 0
        for kb, vb, n in tiers:
            if lo_ <= rank[i] < lo_ + n:
                want_sel.append((1 + i, kb, vb))
                break
            lo_ += n
    assert r.selected == want_sel
    acc, den = _independent((k, v, sv, pages), desc, q, want_sel)
    assert np.array_equal(r.acc, acc) and np.array_equal(r.den, den)
