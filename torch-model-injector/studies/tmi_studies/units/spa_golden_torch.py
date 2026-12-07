"""The fused frame of ``units.spa_frame.attend_frame`` on plain tensors, batched and on any
torch device: the same integers (``acc``, ``den``) and bytes read, computed from the KV
head's int8 keys, values, value scales, pages and centroids directly, with no KV image, no
model and no policy object. ``attend_frame`` stays the reference (NumPy, pinned by the
engine study); ``studies/tests/test_spa_golden_torch.py`` holds this module to it bit for
bit (dense and sparse tiers, ranked and unranked frames, with and without key levels and
the sink, both value representations, the extremes of the int8 range, ``kf`` either side of
8, and the clamp of -128).

Two steps, so a policy or a study checks many frames of one cache cheaply:

``heads = FrameHeads(keys, values, sv16, pages, cent, boundary=, sink=, levels=, repr=,
params=, clamp=)`` holds ``H`` KV heads of one cache: ``keys``, ``values`` ``(H, S, D)``
(or ``(S, D)`` for one head), ``sv16`` ``(H, S)``, ``pages`` ``(H, P, T)`` (the tokens of
the clustered pages, packed, page 0 the sink when ``sink``), ``cent`` ``(H, P, D)`` (their
int8 centroids), the first tail token ``boundary``; the arguments of ``write_kv_image``,
with the same checks. It builds the page keys and values as the engine reads them back at
each precision when a frame first asks for that precision.

``heads.attend(q, head=, pos=, kappa_q=, kf=, tiers=, counts=, dense=)`` runs ``F`` frames:
``q`` ``(F, G, D)`` int8, per frame its KV head, decode row ``pos`` (the tail is
``boundary .. pos``), ``kappa_q`` and ``kf`` (scalars or ``(F,)``); the tier table as
``tiers`` ``((kb, vb, n), ...)`` shared by every frame, or the bits ``tiers`` with per-frame
``counts`` ``(F, n_tiers)``; ``dense`` (bool or ``(F,)``) the unit's dense mode. Returns a
:class:`FrameOut`: ``acc`` ``(F, G, D)`` and ``den`` ``(F, G)`` int64, ``bytes_read``
``(F,)``, ``ranked`` ``(F,)``, ``selected`` ``(F, P)`` key bits per page (0: not read).

``attend_frames_torch(q, keys, values, ..., pos=, ...)`` does both in one call.

**Exactness.** Every score, logit and exponent is an int64 tensor op. The two products
that are matrix products run in float64, where they are exact: a token score is at most
``127 * 127 * D`` (22 bits at ``D = 128``), a centroid score ``G`` times that, and one
page's contribution to ``acc`` is at most ``T * 2**16 * 65535 * 127`` (47 bits at ``T =
16``); ``acc`` and ``den`` accumulate in int64 across pages. Nothing depends on TF32 or the
device.

**The clamp of -128.** The reference takes symmetric int8 (``[-127, 127]``) and refuses
-128. Data from elsewhere (another design's int8 caches) can hold -128: with ``clamp=True``
every -128 in the keys, values, centroids and queries is read as -127 (the count is
``heads.clamped`` and ``FrameOut.clamped``), which is what ``attend_frame`` computes on the
clamped tensors; with ``clamp=False`` (the default) a -128 is refused as the reference
refuses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from . import spa_frame as sf
from .spa_core import BITS, FY, QMAX, REPRS, exp_lut, pad_value

_F64, _I64 = torch.float64, torch.int64


def _long(x: Any, dev: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(dev).long()
    return torch.as_tensor(x, device=dev).long()


def _clamp(x: torch.Tensor, clamp: bool, what: str) -> tuple[torch.Tensor, int]:
    """-128 read as -127 (``clamp``) or refused; anything else outside ``[-127, 127]``
    is refused either way."""
    if x.numel() == 0:
        return x, 0
    if int(x.max()) > QMAX or int(x.min()) < -QMAX - 1:
        raise ValueError(f"{what}: int8 values")
    n = int((x == -QMAX - 1).sum())
    if n and not clamp:
        raise ValueError(f"{what}: -128 is outside the symmetric int8 range the engine "
                         "takes (clamp=True reads it as -127)")
    return (x.clamp_min(-QMAX) if n else x), n


def _truncate(x: torch.Tensor, bits: int, repr: str, pad: float) -> torch.Tensor:  # noqa: A002
    """``spa_core.reconstruct`` of the stored byte of ``x`` from its first ``bits / 2``
    slices (no zero filter): ``spa_core.truncate``."""
    if bits == 8:
        return x.clone()
    k = 8 - bits
    p = pad_value(bits, pad)
    if repr == "twos":
        return ((x >> k) << k) + p
    m = (x.abs() >> k) << k
    return torch.where(x < 0, -(m + p), m + p)


def _level_code(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """``spa_core.level_code``: the page-local unsigned code of an int8 key."""
    r = hi - lo
    return torch.where(r > 0, torch.div((x - lo) * 510 + r, (2 * r).clamp_min(1),
                                        rounding_mode="floor"), torch.zeros_like(x))


def _level_value(c: torch.Tensor, bits: int, lo: torch.Tensor, hi: torch.Tensor,
                 pad: float) -> torch.Tensor:
    """``spa_core.level_value``: the key read back from the first ``bits / 2`` slices of
    its page-local code."""
    k = 8 - bits
    lv = ((c >> k) << k) + (pad_value(bits, pad) if k else 0)
    return lo + torch.div((hi - lo) * lv * 2 + 255, 510, rounding_mode="floor")


@dataclass
class FrameOut:
    """``acc`` ``(F, G, D)`` and ``den`` ``(F, G)`` int64 (``attend_frame``'s), the bytes
    each frame reads (``FrameResult.bytes_read``), whether R1 ran, the key bits of every
    page per frame (``(F, P)``, 0: not read; the sink page is not listed) and how many
    -128 queries were read as -127."""

    acc: torch.Tensor
    den: torch.Tensor
    bytes_read: torch.Tensor
    ranked: torch.Tensor
    selected: torch.Tensor
    clamped: int = 0


class FrameHeads:
    """``H`` KV heads of one cache as plain tensors (module docstring)."""

    def __init__(self, keys: Any, values: Any, sv16: Any, pages: Any, cent: Any, *,
                 boundary: int, sink: bool = True, levels: bool = True,
                 repr: str = "signmag",  # noqa: A002
                 params: sf.FrameParams | None = None, clamp: bool = False,
                 device: Any = None) -> None:
        prm = params or sf.FrameParams()
        t, d = prm.t, prm.d
        dev = device if device is not None else (
            keys.device if torch.is_tensor(keys) else "cpu")
        k, v = _long(keys, dev), _long(values, dev)
        if k.dim() == 2:
            k, v = k[None], v[None]
        sv = _long(sv16, dev).reshape(k.shape[0], -1)
        pg = _long(pages, dev).reshape(k.shape[0], -1, t)
        ce = _long(cent, dev).reshape(k.shape[0], -1, d)
        h, s = k.shape[0], k.shape[1]
        if (k.shape[2] != d or tuple(v.shape) != (h, s, d) or tuple(sv.shape) != (h, s)
                or pg.shape[1] != ce.shape[1]):
            raise ValueError(f"keys, values (H, S, {d}); sv16 (H, S); pages (H, P, {t}); "
                             f"cent (H, P, {d})")
        if repr not in REPRS:
            raise ValueError(f"repr one of {REPRS}")
        if not 0 <= boundary <= s:
            raise ValueError("0 <= boundary <= S")
        k, n1 = _clamp(k, clamp, "keys")
        v, n2 = _clamp(v, clamp, "values")
        ce, n3 = _clamp(ce, clamp, "centroids")
        if sv.numel() and (int(sv.min()) < 1 or int(sv.max()) > 65535):
            raise ValueError("sv16 in 1 .. 65535")
        p = pg.shape[1]
        if p and not torch.equal(pg.reshape(h, -1).sort(-1).values,
                                 torch.arange(boundary, device=dev).expand(h, -1)):
            raise ValueError("the pages hold every token before the boundary once")
        if p * t != boundary:
            raise ValueError("the pages hold every token before the boundary once")
        if sink and (p == 0 or not torch.equal(pg[:, 0], torch.arange(t, device=dev)
                                               .expand(h, -1))):
            raise ValueError("the sink page is page 0, tokens 0 .. T-1 in order")
        self.params, self.device = prm, dev
        self.keys, self.values, self.sv16, self.pages, self.cent = k, v, sv, pg, ce
        self.boundary, self.sink, self.levels, self.repr = int(boundary), bool(sink), \
            bool(levels), repr
        self.clamp, self.clamped = bool(clamp), n1 + n2 + n3
        self.n_heads, self.tokens, self.n_pages = h, s, p
        self.page_first = 1 if sink else 0
        hi = torch.arange(h, device=dev)[:, None, None]
        self._pk = k[hi, pg]  # (H, P, T, D) the int8 keys of every page, slot order
        self._pv = v[hi, pg]
        self._psv = sv[hi, pg]  # (H, P, T)
        if levels and p:
            self._lo = self._pk.amin(2, keepdim=True)
            self._hi = self._pk.amax(2, keepdim=True)
            self._code = _level_code(self._pk, self._lo, self._hi)
        self._kb: dict[int, torch.Tensor] = {}
        self._vb: dict[int, torch.Tensor] = {}
        self._lut = torch.as_tensor(exp_lut(prm.exp_w, prm.exp_f), device=dev)
        #: frames computed at once (the entry tensors are F x E x T x D)
        self.chunk = 64

    # ------------------------------------------------------------------ pages as read
    def page_keys(self, bits: int) -> torch.Tensor:
        """``(H, P, T, D)`` the keys of every page read at ``bits``."""
        if bits not in self._kb:
            if self.levels:
                self._kb[bits] = _level_value(self._code, bits, self._lo, self._hi,
                                              self.params.pad)
            else:
                self._kb[bits] = _truncate(self._pk, bits, self.repr, self.params.pad)
        return self._kb[bits]

    def page_values(self, bits: int) -> torch.Tensor:
        if bits not in self._vb:
            self._vb[bits] = _truncate(self._pv, bits, self.repr, self.params.pad)
        return self._vb[bits]

    # ------------------------------------------------------------------ frames
    def attend(self, q: Any, *, head: Any, pos: Any, kappa_q: Any, kf: Any,
               tiers: Sequence[Sequence[int]], counts: Any = None,
               dense: Any = False) -> FrameOut:
        """``F`` frames (module docstring); ``tiers`` ``((kb, vb, n), ...)``, or with
        ``counts`` ``(F, n_tiers)`` the tiers' ``(kb, vb)`` (an ``n`` given is ignored)."""
        prm, dev = self.params, self.device
        t, d = prm.t, prm.d
        qa = _long(q, dev)
        if qa.dim() == 2:
            qa = qa[None]
        f, g = qa.shape[0], qa.shape[1]
        if qa.shape[2] != d or not 1 <= g < 256:
            raise ValueError(f"q is (F, G, {d}), G in 1..255")
        qa, nq = _clamp(qa, self.clamp, "q")

        def per_frame(x: Any, name: str) -> torch.Tensor:
            a = _long(x, dev).reshape(-1)
            if a.numel() == 1:
                a = a.expand(f)
            if a.numel() != f:
                raise ValueError(f"{name}: one value or one per frame ({f})")
            return a

        hd, ps = per_frame(head, "head"), per_frame(pos, "pos")
        kq, kfr = per_frame(kappa_q, "kappa_q"), per_frame(kf, "kf")
        dn = per_frame(torch.as_tensor(dense, device=dev).long(), "dense").bool()
        if f and (int(hd.min()) < 0 or int(hd.max()) >= self.n_heads):
            raise ValueError(f"head outside 0 .. {self.n_heads - 1}")
        if f and (int(ps.min()) < self.boundary or int(ps.max()) >= self.tokens):
            raise ValueError(f"pos outside the tail {self.boundary} .. {self.tokens - 1}")
        if f and (int(kq.min()) < 0 or int(kq.max()) >= 1 << 16
                  or int(kfr.min()) < -128 or int(kfr.max()) >= 128):
            raise ValueError("kappa_q is u16, kf is i8")
        tl = [tuple(int(v) for v in x) for x in tiers]
        if not 1 <= len(tl) <= sf.MAX_TIERS:
            raise ValueError(f"1 to {sf.MAX_TIERS} tiers")
        for x in tl:
            if x[0] not in BITS or x[1] not in BITS:
                raise ValueError(f"tier {x}: bits from {BITS}")
        if counts is None:
            cnt = torch.tensor([x[2] for x in tl], device=dev, dtype=_I64).expand(f, -1)
        else:
            cnt = _long(counts, dev).reshape(f, len(tl))
        if cnt.numel() and (int(cnt.min()) < 0 or int(cnt.max()) >= 1 << 16):
            raise ValueError("tier counts are u16")
        nc = self.n_pages - self.page_first
        pf = self.page_first
        # R1: rank the candidates by the centroid score (when the first tier is short)
        ranked = (~dn) & (nc > cnt[:, 0])
        rank = torch.arange(nc, device=dev).expand(f, -1).clone()
        if nc and bool(ranked.any()):
            ri = torch.nonzero(ranked).flatten()
            qs = qa[ri].sum(1).to(_F64)  # (R, D)
            score = torch.empty(len(ri), nc, dtype=_I64, device=dev)
            for h in torch.unique(hd[ri]).tolist():  # one head's centroids at a time
                mh = hd[ri] == h
                score[mh] = (qs[mh] @ self.cent[h, pf:].to(_F64).T).round().long()
            order = torch.sort(-score, dim=-1, stable=True).indices  # ties: lower page
            rr = torch.empty_like(order)
            rr.scatter_(-1, order, torch.arange(nc, device=dev).expand_as(order).contiguous())
            rank[ri] = rr
        # tiers per candidate: key and value bits by rank (dense: every candidate at 8)
        kbits = torch.zeros(f, nc, dtype=_I64, device=dev)
        vbits = torch.zeros_like(kbits)
        lo = torch.zeros(f, 1, dtype=_I64, device=dev)
        for i, (kb_, vb_, _) in enumerate(tl):
            m = (rank >= lo) & (rank < lo + cnt[:, i:i + 1])
            kbits = torch.where(m, kb_, kbits)
            vbits = torch.where(m, vb_, vbits)
            lo = lo + cnt[:, i:i + 1]
        kbits = torch.where(dn[:, None], 8, kbits)
        vbits = torch.where(dn[:, None], 8, vbits)
        # the entries of each frame: the sink, the selected pages ascending, the tail pages
        sel = kbits > 0
        n_sel = sel.sum(-1)
        n_tail = ps + 1 - self.boundary
        n_tp = torch.div(n_tail + t - 1, t, rounding_mode="floor")
        acc = torch.zeros(f, g, d, dtype=_I64, device=dev)
        den = torch.zeros(f, g, dtype=_I64, device=dev)
        for lo_f in range(0, f, self.chunk):
            sl = slice(lo_f, min(f, lo_f + self.chunk))
            acc[sl], den[sl] = self._entries(qa[sl], hd[sl], ps[sl], kq[sl], kfr[sl],
                                             kbits[sl], vbits[sl], sel[sl], n_sel[sl],
                                             n_tp[sl])
        # bytes read: the centroids (R1), the sink, per selected page its header and the
        # planes of its bits, the tail's raw pages (each read whole)
        plane = prm.plane
        hb = prm.hdr_bytes(self.levels)
        pb = torch.where(sel, hb + (kbits // 2 + vbits // 2) * plane, 0).sum(-1)
        nbytes = (pb + ranked.long() * nc * d + (prm.raw_page if self.sink else 0)
                  + n_tp * prm.raw_page)
        full = torch.zeros(f, self.n_pages, dtype=_I64, device=dev)
        full[:, pf:] = kbits
        return FrameOut(acc, den, nbytes, ranked, full, nq)


    def _entries(self, qa, hd, ps, kq, kfr, kbits, vbits, sel, n_sel, n_tp):
        """``attend_frame`` steps 3 to 5 for a chunk of frames: every entry's scores,
        reference and contribution at once (exact), then the online recurrence (floor
        shifts and adds, the only sequential part) entry by entry."""
        prm, dev = self.params, self.device
        t, d = prm.t, prm.d
        f, g = qa.shape[0], qa.shape[1]
        nc = kbits.shape[1]
        e_sel = int(n_sel.max()) if f else 0
        e_tail = int(n_tp.max()) if f else 0
        tok = torch.arange(t, device=dev)
        ks, vs, ss, valid, active = [], [], [], [], []
        if self.sink:  # the raw copy of page 0 at 8 bits
            hh, tt = hd[:, None], tok[None]
            ks.append(self.keys[hh, tt][:, None])
            vs.append(self.values[hh, tt][:, None])
            ss.append(self.sv16[hh, tt][:, None])
            valid.append(torch.ones(f, 1, t, dtype=torch.bool, device=dev))
            active.append(torch.ones(f, 1, dtype=torch.bool, device=dev))
        if e_sel:
            cidx = torch.arange(nc, device=dev).expand(f, -1)
            order = torch.sort(torch.where(sel, cidx, nc + cidx), dim=-1).values[:, :e_sel]
            c = order.clamp_max(nc - 1)  # (F, e_sel) candidate index, ascending
            p = c + self.page_first
            kb_, vb_ = kbits.gather(1, c), vbits.gather(1, c)
            hh = hd[:, None].expand_as(p)
            kk = torch.zeros(f, e_sel, t, d, dtype=_I64, device=dev)
            vv = torch.zeros_like(kk)
            act = torch.arange(e_sel, device=dev)[None] < n_sel[:, None]
            for b in BITS:
                mk = act & (kb_ == b)
                if bool(mk.any()):
                    kk[mk] = self.page_keys(b)[hh[mk], p[mk]]
                mv = act & (vb_ == b)
                if bool(mv.any()):
                    vv[mv] = self.page_values(b)[hh[mv], p[mv]]
            ks.append(kk)
            vs.append(vv)
            ss.append(self._psv[hh, p])
            valid.append(act[..., None].expand(-1, -1, t))
            active.append(act)
        if e_tail:
            ti = self.boundary + torch.arange(e_tail, device=dev)[:, None] * t + tok  # (E, T)
            tc = ti.clamp_max(self.tokens - 1)[None].expand(f, -1, -1)
            hh = hd[:, None, None].expand_as(tc)
            act = torch.arange(e_tail, device=dev)[None] < n_tp[:, None]
            ks.append(self.keys[hh, tc])
            vs.append(self.values[hh, tc])
            ss.append(self.sv16[hh, tc])
            valid.append((ti[None] <= ps[:, None, None]) & act[..., None])
            active.append(act)
        kk, vv, sv = torch.cat(ks, 1), torch.cat(vs, 1), torch.cat(ss, 1)  # (F, E, T, ...)
        vm = torch.cat(valid, 1)[:, None]  # (F, 1, E, T)
        act = torch.cat(active, 1)  # (F, E)
        s = torch.einsum("fgd,fetd->fget", qa.to(_F64), kk.to(_F64)).round().long()
        a = s * kq[:, None, None, None]
        sh = (kfr - FY)[:, None, None, None]
        y = torch.where(sh >= 0, a >> sh.clamp_min(0), a << (-sh).clamp_min(0))
        neg = -(1 << 62)
        mb = -((-torch.where(vm, y, torch.full_like(y, neg)).amax(-1)) >> FY)  # (F, G, E)
        mb = torch.where(act[:, None], mb, torch.full_like(mb, neg))
        m = torch.cummax(mb, -1).values  # the reference after each entry
        prev = torch.cat([torch.full_like(m[..., :1], neg), m[..., :-1]], -1)
        started = torch.cumsum(act.long(), -1) - act.long() > 0  # an entry came before
        up = torch.where(started[:, None] & act[:, None], m - prev, torch.zeros_like(m))
        m = torch.where(m == neg, torch.zeros_like(m), m)  # before a frame's first entry
        u = (m[..., None] << FY) - torch.where(vm, y, m[..., None] << FY)
        n = u >> FY
        idx = (u >> (FY - prm.exp_f)) & ((1 << prm.exp_f) - 1)
        e = torch.where(n > prm.exp_w + 1, torch.zeros_like(u),
                        self._lut[idx] >> n.clamp(0, 63))
        e = torch.where(vm, e, torch.zeros_like(e))  # (F, G, E, T)
        w = e * sv[:, None]  # < 2**32
        cont = torch.einsum("fget,fetd->fged", w.to(_F64), vv.to(_F64)).round().long()
        dsum = e.sum(-1)  # (F, G, E)
        acc = torch.zeros(f, g, d, dtype=_I64, device=dev)
        den = torch.zeros(f, g, dtype=_I64, device=dev)
        for j in range(cont.shape[2]):  # the online recurrence: shift by the raise, add
            acc = (acc >> up[..., j, None]) + cont[:, :, j]
            den = (den >> up[..., j]) + dsum[..., j]
        return acc, den

def attend_frames_torch(q: Any, keys: Any, values: Any, sv16: Any, pages: Any, cent: Any, *,
                        boundary: int, pos: Any, kappa_q: Any, kf: Any,
                        tiers: Sequence[Sequence[int]], head: Any = 0, counts: Any = None,
                        dense: Any = False, sink: bool = True, levels: bool = True,
                        repr: str = "signmag",  # noqa: A002
                        params: sf.FrameParams | None = None, clamp: bool = False,
                        device: Any = None) -> FrameOut:
    """:class:`FrameHeads` of the cache, then :meth:`FrameHeads.attend` of the frames."""
    heads = FrameHeads(keys, values, sv16, pages, cent, boundary=boundary, sink=sink,
                       levels=levels, repr=repr, params=params, clamp=clamp, device=device)
    out = heads.attend(q, head=head, pos=pos, kappa_q=kappa_q, kf=kf, tiers=tiers,
                       counts=counts, dense=dense)
    out.clamped += heads.clamped
    return out


__all__ = ["FrameHeads", "FrameOut", "attend_frames_torch"]
