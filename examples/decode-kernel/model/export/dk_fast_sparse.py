"""GPU carrier of the kernel's arithmetic for a SPARSE call: a long dense prefill, then
decode rows on the call's prompt image (torch). The twin of the kernel's
``DkEmulatorSparse`` / ``DkEmulatorUnit(sparse=...)`` (pinned ``model/kernel/model/dk_emu.py``),
for long prompts (4k to 16k tokens at ``l1b``), where the NumPy emulator, one token at a
time, takes hours.

- **Ops**: every op is :class:`dk_fast.Fast`'s (the emulator's arithmetic, checked bit for
  bit by ``check_fast``), in the order of ``DkEmulator.layer``; :meth:`Decoder.layer_rows`
  is ``Fast.forward``'s layer body for any rows, without its statistics.
- **Prefill rows** (positions ``0 .. n_prompt - 1``): the attention unit's dense mode on
  the tail-only image (``DkEmulatorUnit``'s prompt rows): :meth:`Decoder.attend_rows` is
  ``Fast.attend_unit`` for query rows at any positions, in chunks of rows (the same
  integers; at 16k one head's ``[n, G, n]`` score tensor would not fit).
- **Decode rows** (from position ``n_prompt``): the unit's ``attend_frame`` on the
  prompt image of ``dk_pack.kv_image`` (positional pages of 16 tokens behind the sink,
  ``dk_pack.page_centroids``, the boundary given or ``64 floor((n_prompt - 1) / 64)``),
  the tail growing raw, the call's tiers static: the injector's batched golden
  ``spa_golden_torch.FrameHeads`` (held bit-exact to ``attend_frame`` by the injector's
  own tests), built once per layer after the prefill with room for ``capacity`` tokens;
  each decode token's codes are written into it before the row's frame (C7).
  ``dense=True`` reads every page at 8 bits (the unit's dense call on the same image).

:mod:`check_fast_sparse` holds it to the NumPy ``DkEmulatorSparse`` bit for bit (block
inputs, K/V codes and logits) at toy-D and at a short ``l1b`` prompt.
"""

from __future__ import annotations

import numpy as np
import torch

import sys
from pathlib import Path

_K = str(Path(__file__).resolve().parent.parent)   # the pinned kernel's model
if _K not in sys.path:
    sys.path.insert(0, _K)

import dk_fast as FA  # noqa: E402
import dk_pack  # noqa: E402

ftz = FA.ftz


def unit_torch():
    """The injector's ``spa_frame`` and ``spa_golden_torch`` (the attention unit's golden
    and its batched GPU twin), through the framework's bridge."""
    try:                      # a host with the injector's studies on sys.path (lc/ bundle)
        from tmi_studies.units import spa_frame, spa_golden_torch
    except ImportError:
        from agentsparse.bridge import injector

        injector.ensure(studies=True)
        from tmi_studies.units import spa_frame, spa_golden_torch
    return spa_frame, spa_golden_torch


class Decoder:
    """One sequence of a sparse call on ``fast`` (a :class:`dk_fast.Fast`)."""

    def __init__(self, fast: FA.Fast, *, n_prompt: int, tiers, capacity: int,
                 boundary: int | None = None, dense: bool = False, chunk: int = 1024,
                 tail_only: bool = False) -> None:
        """``tail_only``: a dense call on the tail-only image (``DkEmulatorUnit`` without a
        sparse call: every decode row the unit's dense mode over the raw tail, any prompt
        length); ``tiers``, ``boundary`` and ``dense`` are then not used."""
        self.f, self.cfg = fast, fast.cfg
        self.n_prompt, self.capacity = int(n_prompt), int(capacity)
        self.tail_only = bool(tail_only)
        if self.tail_only:
            self.boundary = 0
        else:
            self.boundary = (dk_pack.sparse_boundary(self.n_prompt) if boundary is None
                             else int(boundary))
            if self.boundary % dk_pack.SEGMENT or not dk_pack.SEGMENT <= self.boundary <= n_prompt:
                raise ValueError(f"boundary {self.boundary}")
        self.tiers = dk_pack.check_tiers(tiers)
        self.dense, self.chunk = bool(dense), int(chunk)
        f = fast
        self.KV, self.GQ, self.HD, self.L = f.KV, f.GQ, f.HD, f.L
        dv = f.dev
        self.kc = torch.zeros(self.L, capacity, self.KV, self.HD, dtype=torch.int64, device=dv)
        self.vc = torch.zeros_like(self.kc)
        self.sv = torch.ones(self.L, capacity, self.KV, dtype=torch.int64, device=dv)
        self.heads: list = []
        self.n = 0                                     # tokens in the cache
        fast.sum_sq = self._sum_sq                     # the same sums, one sync (below)

    def _sum_sq(self, x: torch.Tensor) -> torch.Tensor:
        """``Fast.sum_sq`` with one finiteness check at the end instead of one per op: the
        same float32 operations in the same order, each result flushed when subnormal
        (``ftz`` without its check). The terms are squares, so a non-finite intermediate
        (an overflow to inf, or a NaN) stays non-finite to the end, where it is refused as
        ``ftz`` refuses it (status 3)."""
        tiny = FA.TINY
        n = x.shape[0]
        if n <= 8:                       # a decode row: the same float32 ops in NumPy (CPU)
            xs = x.cpu().numpy().astype(np.float32).reshape(n, -1, 16)
            t32 = np.float32(tiny)

            def nflush(a):
                return np.where(np.abs(a) < t32, a * np.float32(0), a).astype(np.float32)

            q = np.zeros((n, 16), dtype=np.float32)
            for k in range(xs.shape[1]):
                sg = xs[:, k]
                q = nflush(q + nflush(sg * sg))
            while q.shape[1] > 1:
                q = nflush(q[:, 0::2] + q[:, 1::2])
            return ftz(torch.from_numpy(np.ascontiguousarray(q[:, 0])).to(x.device))

        def flush(a):
            return torch.where(a.abs() < tiny, a * 0, a)

        seg = x.view(n, -1, 16)
        p = torch.zeros(n, 16, dtype=torch.float32, device=x.device)
        for k in range(seg.shape[1]):
            s = seg[:, k]
            p = flush(p + flush(s * s))
        while p.shape[1] > 1:
            p = flush(p[:, 0::2] + p[:, 1::2])
        return ftz(p[:, 0])

    # .. attention ......................................................................

    def attend_rows(self, qc, kappa, kc, vc, sv, qpos):
        """``Fast.attend_unit`` for query rows at positions ``qpos`` (``[m]``, int64, every
        row ``p`` reading keys ``0 .. p``) over the keys ``kc, vc, sv`` (``[S, KV, ...]``):
        per KV head the tail-only image's raw pages of ``T`` tokens in order, ``y =
        logit2(q . k)``, the page reference ``mb = ceil(max y / 256)``, the running
        reference ``m`` (its rise ``up`` floor-shifts ``acc`` and ``den``), ``e =
        exp2_neg(y, m)``, ``acc += (e sv) . v``, ``den += sum e``.

        The same integers, computed with fewer launches: every page's reference after it
        is the running maximum of the pages' ``mb`` (``cummax``), so every page's ``e`` and
        contribution come out at once; the recurrence ``acc = (acc >> up) + c`` is then
        run only at the pages where some row's reference rises (a shift of 0 is the
        identity, so the contributions of the pages between are added as one integer
        sum). Rows go in chunks sized to the memory budget."""
        f = self.f
        T, FY, W, EF = f.UNIT_T, f.UNIT_FY, f.UNIT_EXP_W, f.UNIT_EXP_F
        lut = f.unit_lut()
        kq, kf = f.kappa_fixed(kappa)
        KV, G, HD, dv = self.KV, self.GQ, self.HD, f.dev
        m_all = qc.shape[0]
        acc = torch.zeros(m_all, KV, G, HD, dtype=torch.int64, device=dv)
        den = torch.zeros(m_all, KV, G, dtype=torch.int64, device=dv)
        neg = -(1 << 60)
        order = torch.argsort(qpos)
        bad = torch.zeros((), dtype=torch.bool, device=dv)
        r0 = 0
        while r0 < m_all:
            top_all = int(qpos[order[min(m_all, r0 + self.chunk) - 1]]) + 1   # conservative
            P = -(-top_all // T)
            rows = max(8, min(self.chunk, (1 << 27) // max(1, KV * G * P * HD)))
            idx = order[r0:r0 + rows]
            r0 += rows
            pos = qpos[idx]
            top = int(pos.max()) + 1
            P = -(-top // T)
            n = P * T
            m = idx.shape[0]
            kpad = torch.zeros(n, KV, HD, dtype=torch.float64, device=dv)
            vpad = torch.zeros_like(kpad)
            spad = torch.zeros(n, KV, dtype=torch.int64, device=dv)
            kpad[:top], vpad[:top], spad[:top] = kc[:top], vc[:top], sv[:top]
            s = torch.einsum("mjgd,tjd->mjgt", qc[idx].to(torch.float64), kpad).to(torch.int64)
            a = s * kq[idx][:, :, None, None]
            sh = (kf[idx] - FY)[:, :, None, None]
            y = torch.where(sh >= 0, a >> torch.clamp(sh, min=0), a << torch.clamp(-sh, min=0))
            del s, a
            valid = (torch.arange(n, device=dv)[None, :] <= pos[:, None])[:, None, None, :]
            y = torch.where(valid, y, torch.full_like(y, neg)).view(m, KV, G, P, T)
            vm = valid.view(m, 1, 1, P, T)
            act = (torch.arange(P, device=dv)[None, :] * T <= pos[:, None])[:, None, None, :]
            mb = -((-y.amax(-1)) >> FY)
            mb = torch.where(act, mb, torch.full_like(mb, neg))
            mref = torch.cummax(mb, dim=-1).values                       # [m, KV, G, P]
            up = torch.cat([torch.zeros_like(mref[..., :1]), mref[..., 1:] - mref[..., :-1]], -1)
            up = torch.where(act, up, torch.zeros_like(up))
            u = torch.where(vm, (mref[..., None] << FY) - y, torch.zeros_like(y))
            bad |= (u < 0).any()
            nn_ = u >> FY
            ii = (u >> (FY - EF)) & ((1 << EF) - 1)
            e = torch.where(nn_ > W + 1, torch.zeros_like(u), lut[ii] >> torch.clamp(nn_, max=63))
            e = torch.where(vm, e, torch.zeros_like(e))                  # [m, KV, G, P, T]
            del y, u, nn_, ii
            es = (e * spad.view(P, T, KV).permute(2, 0, 1)[None, :, None]).to(torch.float64)
            cont = torch.einsum("mjgpt,ptjd->mjgpd", es,
                                vpad.view(P, T, KV, HD)).to(torch.int64)  # [m, KV, G, P, HD]
            dsum = e.sum(-1)                                             # [m, KV, G, P]
            del es, e
            rise = torch.nonzero((up > 0).flatten(0, 2).any(0)).flatten().tolist()
            aj = torch.zeros(m, KV, G, HD, dtype=torch.int64, device=dv)
            dj = torch.zeros(m, KV, G, dtype=torch.int64, device=dv)
            start = 0
            for b in rise:                      # pages where some row's reference rises
                if b > start:
                    aj = aj + cont[:, :, :, start:b].sum(3)
                    dj = dj + dsum[..., start:b].sum(3)
                aj = (aj >> up[..., b, None]) + cont[:, :, :, b]
                dj = (dj >> up[..., b]) + dsum[..., b]
                start = b + 1
            if P > start:
                aj = aj + cont[:, :, :, start:].sum(3)
                dj = dj + dsum[..., start:].sum(3)
            acc[idx], den[idx] = aj, dj
        if bool(bad):
            raise ValueError("unit attend: the reference is below a logit")
        return acc, den

    def _build_heads(self) -> None:
        if self.tail_only:
            self.heads = ["tail"] * self.L      # no image: decode rows read the raw tail
            return
        self._build_paged()

    def _build_paged(self) -> None:
        """Per layer the batched golden on the prompt image: positional pages of the
        first ``boundary`` tokens, their centroids (``dk_pack.page_centroids`` of the
        prompt's keys, one scale per (layer, KV head)), room for ``capacity`` tokens."""
        sf, sgt = unit_torch()
        b, T = self.boundary, self.cfg.T
        pages = np.arange(b).reshape(-1, T)
        prm = sf.FrameParams(t=T, d=self.HD)
        self.heads = []
        for ly in range(self.L):
            kp = self.kc[ly, :self.n_prompt].cpu().numpy()             # [N, KV, HD]
            cent = np.stack([dk_pack.page_centroids(kp[:, j], pages) for j in range(self.KV)])
            pg = torch.from_numpy(np.broadcast_to(pages, (self.KV, *pages.shape)).copy())
            h = sgt.FrameHeads(self.kc[ly].transpose(0, 1), self.vc[ly].transpose(0, 1),
                               self.sv[ly].transpose(0, 1), pg.to(self.f.dev),
                               torch.from_numpy(cent).to(self.f.dev), boundary=b,
                               sink=True, levels=True, repr="signmag", params=prm,
                               device=self.f.dev)
            self.heads.append(h)

    def _attend_decode(self, ly, qc, kappa, pos: int):
        if self.tail_only:
            acc, den = self.attend_rows(qc, kappa, self.kc[ly], self.vc[ly], self.sv[ly],
                                        torch.tensor([pos], device=self.f.dev))
            return acc, den, None
        h = self.heads[ly]
        for name, src in (("keys", self.kc), ("values", self.vc), ("sv16", self.sv)):
            getattr(h, name)[:, pos] = src[ly, pos]          # the row's own token (C7)
        kq, kf = self.f.kappa_fixed(kappa)
        out = h.attend(qc[0], head=torch.arange(self.KV, device=self.f.dev), pos=pos,
                       kappa_q=kq[0], kf=kf[0], tiers=self.tiers, dense=self.dense)
        if self.capacity > self.FREE_READS_ABOVE:
            # the pages as read at each width are a cache of pure functions of the page codes,
            # made again on the next call; at 64k, 16 layers of them do not fit 48 GB
            h._kb.clear()
            h._vb.clear()
        return out.acc[None], out.den[None], out

    FREE_READS_ABOVE = 32768

    # .. a layer for any rows ...........................................................

    def layer_rows(self, ly: int, h: torch.Tensor, pos: torch.Tensor, attn):
        """Layer ``ly`` on rows ``h [m, D_MODEL]`` at positions ``pos [m]``: ``Fast.forward``'s
        body; the rows' K/V codes go into the cache before ``attn(ly, qc, kappa)``."""
        f = self.f
        n, KV, GQ, HD = h.shape[0], self.KV, self.GQ, self.HD
        c, z, s = f.act_quant(f.rmsnorm(h, f.gain[2 * ly]))
        y = f.lin(f"qkv{ly}", c, z, s).view(n, KV, GQ + 2, HD)
        qk = f.rope(y[:, :, :GQ + 1], pos)
        q, k, v = qk[:, :, :GQ], qk[:, :, GQ], y[:, :, GQ + 1]
        kval = ftz(k * f.inv_s_k[ly][None])
        kc = torch.clamp(torch.round(kval.to(torch.float64)).to(torch.int64), -127, 127)
        vval, s_v = f.sym_quant(v, dims=(2,))
        vc = f.rint_clip(vval, -127, 127)
        svval = ftz(s_v[..., 0] * f.inv_sigma[ly][None])
        sv = torch.clamp(torch.round(svval.to(torch.float64)).to(torch.int64), 1, 65535)
        qp = ftz(q * f.s_k[ly][None, :, None, :])
        qval, s_q = f.sym_quant(qp, dims=(2, 3))
        qc = f.rint_clip(qval, -127, 127)
        kappa = ftz(s_q[:, :, 0, 0] * f.kappa_c)
        self.kc[ly, pos], self.vc[ly, pos], self.sv[ly, pos] = kc, vc, sv
        acc, den = attn(ly, qc, kappa)
        o = f.attn_norm(acc, den, ly).reshape(n, -1)
        # the rest of the layer is per row: in row chunks (a 64k prefill's MLP tensors did not
        # fit 48 GB); every op below acts on each row alone, so the chunking changes no bit
        out = []
        for i in range(0, n, self.MLP_ROWS):
            oi, hi = o[i:i + self.MLP_ROWS], h[i:i + self.MLP_ROWS]
            c, z, s = f.act_quant(oi)
            x2 = ftz(hi + f.lin(f"o{ly}", c, z, s))
            c, z, s = f.act_quant(f.rmsnorm(x2, f.gain[2 * ly + 1]))
            gu = f.lin(f"gu{ly}", c, z, s)
            a = f.swiglu(gu[:, 0::2], gu[:, 1::2])
            if f.hadamard:
                a = f.had(a, ly)
            c, z, s = f.act_quant(a)
            out.append(ftz(x2 + f.lin(f"down{ly}", c, z, s)))
        return out[0] if len(out) == 1 else torch.cat(out)

    MLP_ROWS = 8192

    def head(self, h: torch.Tensor) -> torch.Tensor:
        f = self.f
        c, z, s = f.act_quant(f.rmsnorm(h, f.gain[2 * self.L]))
        return f.head_lin(c, z, s)

    # .. the sequence ...................................................................

    def prefill(self, toks, *, keep: bool = False) -> dict:
        """Rows ``0 .. n_prompt - 1`` (dense, batched). Returns the last row's logits (CPU
        float32) and, with ``keep``, every block input ``[L + 1, n, D_MODEL]``."""
        f = self.f
        n = self.n_prompt
        if len(toks) != n:
            raise ValueError(f"the prompt has {len(toks)} tokens, the call {n}")
        T = torch.as_tensor(np.asarray(toks, dtype=np.int64), device=f.dev)
        pos = torch.arange(n, device=f.dev)
        h = f.embed(T)
        blocks = [h.cpu().numpy()] if keep else []

        def attn(ly, qc, kappa):
            return self.attend_rows(qc, kappa, self.kc[ly], self.vc[ly], self.sv[ly], pos)

        for ly in range(self.L):
            h = self.layer_rows(ly, h, pos, attn)
            if keep:
                blocks.append(h.cpu().numpy())
        self.n = n
        self._build_heads()
        out = {"logits": self.head(h[-1:])[0].cpu().numpy()}
        if keep:
            out["block_in"] = np.stack(blocks)
        return out

    def step(self, tok: int, *, keep: bool = False) -> dict:
        """One decode row: token ``tok`` at position ``self.n``. Returns its logits, the
        selected pages' key bits per layer and KV head, and with ``keep`` its block inputs
        ``[L + 1, D_MODEL]``."""
        f = self.f
        p = self.n
        if p >= self.capacity:
            raise ValueError(f"position {p}: past the call's capacity {self.capacity}")
        pos = torch.tensor([p], device=f.dev)
        h = f.embed(torch.tensor([int(tok)], device=f.dev))
        blocks = [h[0].cpu().numpy()] if keep else []
        sel = []

        def attn(ly, qc, kappa):
            acc, den, out = self._attend_decode(ly, qc, kappa, p)
            sel.append(out.selected if out is not None else None)
            return acc, den

        for ly in range(self.L):
            h = self.layer_rows(ly, h, pos, attn)
            if keep:
                blocks.append(h[0].cpu().numpy())
        self.n = p + 1
        out = {"logits": self.head(h)[0].cpu().numpy(), "selected": sel}
        if keep:
            out["block_in"] = np.stack(blocks)
        return out

    def fork(self, *, tiers=None, dense: bool | None = None) -> "Decoder":
        """A copy of this decoder after its prefill, with its own caches and the call's
        ``tiers`` / ``dense`` (one prefill serves several budgets: the prefill rows do not
        depend on them)."""
        import copy

        if not self.heads:
            raise ValueError("fork after the prefill")
        d = copy.copy(self)
        d.kc, d.vc, d.sv = self.kc.clone(), self.vc.clone(), self.sv.clone()
        d.tiers = dk_pack.check_tiers(tiers) if tiers is not None else self.tiers
        d.dense = self.dense if dense is None else bool(dense)
        d._build_heads()
        return d

    def codes(self, ly: int, n: int | None = None):
        """The cache's codes of layer ``ly``, positions ``0 .. n-1`` (NumPy): ``k, v, sv``."""
        n = self.n if n is None else n
        return (self.kc[ly, :n].cpu().numpy(), self.vc[ly, :n].cpu().numpy(),
                self.sv[ly, :n].cpu().numpy())


def step_rows(decs: list[Decoder], toks: list[int]) -> list[np.ndarray]:
    """One decode row of every decoder in ``decs`` at once, all at the same position (forks
    of one prefill, one per budget): the layers' row-wise ops run on the ``m`` rows
    together (each op is per row, so a row's bits do not depend on the others: ``lin`` is an
    exact integer product, every quantiser and norm reduces within its row), each row's
    K/V codes go into its own decoder's cache and its frame reads its own decoder's image.
    Returns each row's logits."""
    d0 = decs[0]
    f, p = d0.f, d0.n
    if any(d.n != p for d in decs) or any(d.f is not f for d in decs):
        raise ValueError("step_rows: forks of one prefill at one position")
    if p >= min(d.capacity for d in decs):
        raise ValueError(f"position {p}: past a call's capacity")
    m = len(decs)
    pos = torch.full((m,), p, device=f.dev, dtype=torch.int64)
    h = f.embed(torch.tensor([int(t) for t in toks], device=f.dev))
    KV, GQ, HD = d0.KV, d0.GQ, d0.HD
    for ly in range(d0.L):
        c, z, s = f.act_quant(f.rmsnorm(h, f.gain[2 * ly]))
        y = f.lin(f"qkv{ly}", c, z, s).view(m, KV, GQ + 2, HD)
        qk = f.rope(y[:, :, :GQ + 1], pos)
        q, k, v = qk[:, :, :GQ], qk[:, :, GQ], y[:, :, GQ + 1]
        kval = ftz(k * f.inv_s_k[ly][None])
        kc = torch.clamp(torch.round(kval.to(torch.float64)).to(torch.int64), -127, 127)
        vval, s_v = f.sym_quant(v, dims=(2,))
        vc = f.rint_clip(vval, -127, 127)
        svval = ftz(s_v[..., 0] * f.inv_sigma[ly][None])
        sv = torch.clamp(torch.round(svval.to(torch.float64)).to(torch.int64), 1, 65535)
        qp = ftz(q * f.s_k[ly][None, :, None, :])
        qval, s_q = f.sym_quant(qp, dims=(2, 3))
        qc = f.rint_clip(qval, -127, 127)
        kappa = ftz(s_q[:, :, 0, 0] * f.kappa_c)
        accs, dens = [], []
        for i, d in enumerate(decs):
            d.kc[ly, p], d.vc[ly, p], d.sv[ly, p] = kc[i], vc[i], sv[i]
            a_, d_, _ = d._attend_decode(ly, qc[i:i + 1], kappa[i:i + 1], p)
            accs.append(a_)
            dens.append(d_)
        o = f.attn_norm(torch.cat(accs), torch.cat(dens), ly).reshape(m, -1)
        c, z, s = f.act_quant(o)
        x2 = ftz(h + f.lin(f"o{ly}", c, z, s))
        c, z, s = f.act_quant(f.rmsnorm(x2, f.gain[2 * ly + 1]))
        gu = f.lin(f"gu{ly}", c, z, s)
        a = f.swiglu(gu[:, 0::2], gu[:, 1::2])
        if f.hadamard:
            a = f.had(a, ly)
        c, z, s = f.act_quant(a)
        h = ftz(x2 + f.lin(f"down{ly}", c, z, s))
    for d in decs:
        d.n = p + 1
    return list(d0.head(h).cpu().numpy())


def pick(logits: np.ndarray) -> int:
    """The emulator's token choice (``_DkBase.pick``: the first maximum)."""
    return int(np.argmax(logits))


__all__ = ["Decoder", "pick", "step_rows", "unit_torch"]
