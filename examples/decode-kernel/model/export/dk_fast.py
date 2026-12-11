"""GPU fast path of the decode-kernel emulator's arithmetic at ``l1b`` (torch).

The same ops as ``DkEmulator`` (pinned ``model/kernel/model/dk_emu.py``) and
its ``had``, in the same declared order, batched over the positions of one
teacher-forced sequence: every op of the emulator is per position except ``attend``,
which reads the codes appended at positions ``0 .. p``, so running layer ``l`` for all
positions at once gives what the step-by-step prefill gives. It is a speed copy, not a
definition: :mod:`check_fast` shows it equals the NumPy emulator bit for bit on full
steps and on sampled late positions (``docs/contracts/bridge.md``, "Unit golden model").

How exactness is kept on a GPU:

- integer sums (``lin``, the head, the attention's dot products and weighted sums) are
  float64 matrix products of integers: every partial sum is an integer below 2^53
  (``lin`` below 2^43, contract 3.3; attention below 2^50 at 2,048 positions, checked), so
  any summation order gives the exact integer;
- every float32 op is one torch elementwise kernel (IEEE add, subtract, multiply,
  correctly rounded division), never fused, and its result is flushed to zero when
  subnormal, as ``dk_fp.ftz``;
- ``rsqrt`` (an own function, correctly rounded) runs on the CPU in ``dk_fp.rsqrt``;
- integer-to-float conversions go through float64 (exact) to float32 (one rounding).

``had`` (recipe.md D1) is optional: ``hadamard=False`` is the pinned emulator as is.
"""

from __future__ import annotations

import math

import numpy as np
import torch

TINY = 2.0 ** -126


class NonFinite(FloatingPointError):
    pass


def ftz(a: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(a).all():
        raise NonFinite("non-finite float result (status 3)")
    return torch.where(a.abs() < TINY, a * 0, a)


def i2f(n: torch.Tensor) -> torch.Tensor:
    """int64 (or float64 holding an exact integer) to float32, round to nearest even."""
    return n.to(torch.float64).to(torch.float32)


def hq_to_fixed(x: torch.Tensor, f: torch.Tensor, w: int) -> tuple[torch.Tensor, int]:
    """dk_emu.hq_to_fixed on float32 rows ``x`` with ``F`` per row ``f``: half away from
    zero on the magnitude, a subnormal 0, ``w``-bit two's complement saturating."""
    u = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e = (u >> 23) & 0xFF
    sig = torch.where(e == 0, torch.zeros_like(u), (u & 0x7FFFFF) | (1 << 23))
    k = e - 150 + f[:, None]
    left = sig << torch.clamp(k, 0, 38)
    r = torch.clamp(-k, 1, 26)
    right = (sig + (torch.ones_like(r) << (r - 1))) >> r
    mag = torch.where(k >= 0, left, right)
    q = torch.where((u >> 31) == 1, -mag, mag)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return torch.clamp(q, lo, hi), int(((q < lo) | (q > hi)).sum())


def wht_int(x: torch.Tensor) -> torch.Tensor:
    """dk_emu.hq_butterflies on rows: the float ``had``'s stage order, exact integers."""
    n0, n = x.shape
    step = 1
    while step < n:
        y = x.reshape(n0, n // (2 * step), 2, step)
        x = torch.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], dim=2).reshape(n0, n)
        step *= 2
    return x


def hq_codes(y: torch.Tensor, f: torch.Tensor, qmax: int, mq: int, had_inv: float):
    """dk_emu.hq_codes and down_in_hadq's ``s`` on integer rows: codes, z, s."""
    lo = torch.clamp(y.min(dim=1).values, max=0)
    hi = torch.clamp(y.max(dim=1).values, min=0)
    R = hi - lo
    deg = R == 0
    Rs = torch.where(deg, torch.ones_like(R), R)
    K = torch.frexp(Rs.to(torch.float64))[1].to(torch.int64) + mq   # bitlength (R < 2^53)
    M = ((qmax << (K + 1)) // Rs + 1) >> 1
    half = torch.ones_like(K) << (K - 1)
    z = torch.clamp((-lo * M + half) >> K, 0, qmax)
    codes = torch.clamp(((y * M[:, None] + half[:, None]) >> K[:, None]) + z[:, None], 0, qmax)
    t = torch.ldexp(Rs.to(torch.float32), -f.to(torch.float32))       # f32(R) 2^-F, nearest even
    t = torch.where(t.abs() < 2.0 ** -126, torch.zeros_like(t), t)
    rg = ftz(t * torch.tensor(had_inv, dtype=torch.float32, device=y.device))
    s = ftz(rg * torch.tensor(np.float32(1.0 / qmax), device=y.device))
    codes = torch.where(deg[:, None], torch.zeros_like(codes), codes)
    z = torch.where(deg, torch.zeros_like(z), z)
    s = torch.where(deg, torch.zeros_like(s), s)
    return codes, z, s


class Fast:
    """The emulator's arithmetic at ``l1b`` on ``device`` for tensors ``t`` (the export's
    logical tensors, NumPy)."""

    def __init__(self, t: dict, cfg, *, device: str, hadamard: bool, bits: int = 8,
                 rsqrt_cpu=None, sig_table: np.ndarray | None = None) -> None:
        self.cfg, self.dev, self.hadamard = cfg, torch.device(device), hadamard
        self.qmax = (1 << bits) - 1
        self.attn_mode = "p5"
        self.kmax = None
        self.D, self.HD, self.KV, self.GQ, self.L = (cfg.D_MODEL, cfg.HEAD_DIM, cfg.N_KV,
                                                     cfg.G_Q, cfg.L)
        dv = self.dev
        self.rsqrt_cpu = rsqrt_cpu
        self.W = {}
        self.E = {}
        for ly in range(cfg.L):
            for name, *_ in cfg.matrices():
                w = torch.from_numpy(t[f"w_{name}{ly}"].astype(np.float64))
                m = torch.from_numpy(t[f"m_{name}{ly}"].astype(np.float64))
                wm = (w.view(w.shape[0], -1, cfg.GROUP) * m[:, :, None]).view(w.shape)
                self.W[f"{name}{ly}"] = wm.to(dv)
                self.E[f"{name}{ly}"] = torch.from_numpy(
                    t[f"e_{name}{ly}"].astype(np.int64)).to(dv)
        wh = 16 * t["w_head_hi"].astype(np.int16) + t["w_head_lo"].astype(np.int16)
        self.Wh = torch.from_numpy(wh.astype(np.float64)).to(dv)
        self.mh = torch.from_numpy(t["m_head"].astype(np.float64)).to(dv)
        self.eh = torch.from_numpy(t["e_head"].astype(np.int64)).to(dv)
        self.emb = torch.from_numpy(t["emb"].astype(np.float32)).to(dv)
        self.m_emb = torch.from_numpy(t["m_emb"].astype(np.int64)).to(dv)
        self.e_emb = torch.from_numpy(t["e_emb"].astype(np.int64)).to(dv)
        self.gain = torch.from_numpy(t["gain"]).to(dv)
        self.rope_t = torch.from_numpy(t["rope"]).to(dv)
        self.s_k = torch.from_numpy(t["s_k"]).to(dv)
        self.inv_s_k = torch.from_numpy(t["inv_s_k"]).to(dv)
        self.sigma = torch.from_numpy(t["sigma"]).to(dv)
        self.inv_sigma = torch.from_numpy(t["inv_sigma"]).to(dv)
        self.sig = torch.from_numpy(np.asarray(sig_table if sig_table is not None
                                               else t["sig_table"], np.float32)).to(dv)
        self.kappa_c = torch.tensor(math.log2(math.e) / math.sqrt(self.HD),
                                    dtype=torch.float32, device=dv)
        exp2 = __import__("dk_fp").EXP2
        self.exp2 = torch.tensor(exp2, dtype=torch.int64, device=dv)
        self.had_inv = (torch.tensor(1.0, dtype=torch.float32)
                        / (torch.tensor(64.0, dtype=torch.float32)
                           * torch.tensor(math.sqrt(2), dtype=torch.float32))).to(dv)
        self.f = lambda v: torch.tensor(v, dtype=torch.float32, device=dv)
        # HADQ (kernel contract 6.1 down_in_hadq, the kernel's definition since 2026-11-28):
        # when the tensors carry hq_f, had() + act_quant() at site 3 are the fixed-point
        # transform fused with the quantiser, bit for bit dk_emu.down_in_hadq
        self.hq_f = (torch.from_numpy(np.asarray(t["hq_f"], dtype=np.int64)).to(dv)
                     if cfg.p.get("HADQ") and "hq_f" in t else None)
        self.hq_w, self.hq_mq = int(cfg.p.get("HQ_W", 24)), int(cfg.p.get("HQ_MQ", 8))
        self._hqp = None

    def set_key_scale(self, s_k: np.ndarray, inv_s_k: np.ndarray) -> None:
        """Another static key scale ``s_k [L, KV, HD]`` (and its ``recip``), same format."""
        self.s_k = torch.from_numpy(np.asarray(s_k, np.float32)).to(self.dev)
        self.inv_s_k = torch.from_numpy(np.asarray(inv_s_k, np.float32)).to(self.dev)

    def start_kmax(self) -> None:
        """Start a calibration: the largest |k| per (layer, KV head, channel) and the
        largest per-token value scale s_v per (layer, KV head) seen by ``forward``."""
        self.kmax = torch.zeros(self.L, self.KV, self.HD, dtype=torch.float32, device=self.dev)
        self.svmax = torch.zeros(self.L, self.KV, dtype=torch.float32, device=self.dev)

    def set_value_base(self, sigma: np.ndarray, inv_sigma: np.ndarray) -> None:
        """Another static value-scale base ``sigma [L, KV]`` (and its ``recip``)."""
        self.sigma = torch.from_numpy(np.asarray(sigma, np.float32)).to(self.dev)
        self.inv_sigma = torch.from_numpy(np.asarray(inv_sigma, np.float32)).to(self.dev)

    # .. element ops ......................................................................

    def embed(self, toks: torch.Tensor) -> torch.Tensor:
        m = self.m_emb[toks].to(torch.float64)
        t = ftz(torch.ldexp(m, -self.e_emb[toks].to(torch.float64)).to(torch.float32))
        return ftz(self.emb[toks] * t[:, None])

    def sum_sq(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        seg = x.view(n, -1, 16)
        p = torch.zeros(n, 16, dtype=torch.float32, device=self.dev)
        for k in range(seg.shape[1]):
            s = seg[:, k]
            p = ftz(p + ftz(s * s))
        while p.shape[1] > 1:
            p = ftz(p[:, 0::2] + p[:, 1::2])
        return p[:, 0]

    def rsqrt(self, x: torch.Tensor) -> torch.Tensor:
        r = self.rsqrt_cpu(x.cpu().numpy())
        return torch.from_numpy(np.asarray(r, dtype=np.float32)).to(self.dev)

    def rmsnorm(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        ms = ftz(self.sum_sq(x) * self.f(1.0 / self.D))
        r = self.rsqrt(ftz(ms + self.f(self.cfg.RMS_EPS)))
        return ftz(ftz(x * r[:, None]) * g[None, :])

    def act_quant(self, x: torch.Tensor):
        """Contract 6.1 act_quant per row: codes (int64), z (int64), s (f32); after a
        fixed-point :meth:`had`, ``down_in_hadq``'s fused quantiser on its integers."""
        if self._hqp is not None:
            y, f = self._hqp
            self._hqp = None
            return hq_codes(y, f, self.qmax, self.hq_mq, float(self.had_inv))
        q = self.qmax
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        lo = torch.minimum(x.min(dim=1).values, zero)
        hi = torch.maximum(x.max(dim=1).values, zero)
        rg = ftz(hi - lo)
        deg = rg == 0
        rgs = torch.where(deg, torch.ones_like(rg), rg)
        inv = ftz(self.f(q) * ftz(self.f(1.0) / rgs))
        z = torch.clamp(torch.round(ftz(-lo * inv).to(torch.float64)).to(torch.int64), 0, q)
        v = ftz(x * inv[:, None])
        s = ftz(rg * self.f(1.0 / q))
        codes = torch.clamp(torch.round(v.to(torch.float64)).to(torch.int64) + z[:, None], 0, q)
        codes = torch.where(deg[:, None], torch.zeros_like(codes), codes)
        z = torch.where(deg, torch.zeros_like(z), z)
        s = torch.where(deg, torch.zeros_like(s), s)
        return codes, z, s

    def row_scale(self, acc: torch.Tensor, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """``acc [n, rows]`` (float64 exact integers), ``s [n]``, ``e [rows]``."""
        t = torch.ldexp(s.to(torch.float64)[:, None], -e.to(torch.float64)[None, :])
        t = ftz(t.to(torch.float32))
        return ftz(i2f(acc) * t)

    def lin(self, key: str, c, z, s) -> torch.Tensor:
        # rows in chunks of LIN_ROWS (a 64k prefill's float64 products did not fit 48 GB);
        # each output row depends on its own input row only, and the float64 sums of integer
        # products are exact, so the chunking changes no bit
        out = []
        for i in range(0, c.shape[0], self.LIN_ROWS):
            xd = (c[i:i + self.LIN_ROWS] - z[i:i + self.LIN_ROWS, None]).to(torch.float64)
            out.append(self.row_scale(xd @ self.W[key].T, s[i:i + self.LIN_ROWS], self.E[key]))
        return out[0] if len(out) == 1 else torch.cat(out)

    LIN_ROWS = 8192

    def head_lin(self, c, z, s) -> torch.Tensor:
        xd = (c - z[:, None]).to(torch.float64)
        out = []
        for i in range(0, xd.shape[0], 256):
            acc = (xd[i:i + 256] @ self.Wh.T) * self.mh[None, :]
            out.append(self.row_scale(acc, s[i:i + 256], self.eh))
        return torch.cat(out)

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """``x [n, ..., HD]``, table rows at ``pos [n]``; pairs (c, c + HD/2)."""
        h = self.HD // 2
        row = self.rope_t[pos]
        shp = (row.shape[0],) + (1,) * (x.dim() - 2) + (h,)
        cs, sn = row[:, :h].reshape(shp), row[:, h:].reshape(shp)
        lo, hi = x[..., :h], x[..., h:]
        return torch.cat([ftz(ftz(lo * cs) - ftz(hi * sn)), ftz(ftz(lo * sn) + ftz(hi * cs))],
                         dim=-1)

    def sym_quant(self, x: torch.Tensor, dims):
        """``a = max |x|`` over ``dims``; values ``x * (127 * recip(a))``, scale ``a/127``;
        ``a = 0``: values 0, scale 1."""
        a = x.abs().amax(dim=dims, keepdim=True)
        deg = a == 0
        a1 = torch.where(deg, torch.ones_like(a), a)
        kq = ftz(self.f(127.0) * ftz(self.f(1.0) / a1))
        val = torch.where(deg, torch.zeros_like(x), ftz(x * kq))
        sc = torch.where(deg, torch.ones_like(a), ftz(a1 * self.f(1.0 / 127)))
        return val, sc

    @staticmethod
    def rint_clip(v: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        return torch.clamp(torch.round(v.to(torch.float64)).to(torch.int64), lo, hi)

    def kappa_fixed(self, kappa: torch.Tensor):
        b = kappa.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        eb = b >> 23
        if bool(((b >> 31) != 0).any()) or bool(((eb == 0) | (eb == 255)).any()):
            raise FloatingPointError("kappa must be a positive normal float")
        m = (1 << 23) | (b & 0x7FFFFF)
        q, rem = m >> 8, m & 0xFF
        q = q + (rem >= 128).to(torch.int64)          # half up (dk_fp at da113ec, C21 K1)
        kf = 142 - eb
        top = q == (1 << 16)
        q = torch.where(top, torch.full_like(q, 1 << 15), q)
        kf = torch.where(top, kf - 1, kf)
        if bool(((kf < 0) | (kf > 127)).any()):
            raise OverflowError("kappa_fixed: shift outside 0..127")
        return q, kf

    def exp2_weights(self, d: torch.Tensor, kf: torch.Tensor) -> torch.Tensor:
        ip = d >> kf
        fp = d & ((torch.ones_like(kf) << kf) - 1)
        idx = torch.where(kf >= 6, fp >> torch.clamp(kf - 6, min=0),
                          fp << torch.clamp(6 - kf, min=0))
        w = self.exp2[torch.clamp(idx, 0, 63)] >> torch.clamp(ip, max=62)
        return torch.where(ip < 17, w, torch.zeros_like(w))

    def attend(self, qc, kappa, kc, vc, sv):
        """Dense P5 per KV head over the causal history. ``qc [n, KV, G, HD]`` int64,
        ``kappa [n, KV]`` f32, ``kc, vc [n, KV, HD]`` int64, ``sv [n, KV]`` int64.
        Returns ``acc [n, KV, G, HD]``, ``den [n, KV, G]`` int64."""
        n = qc.shape[0]
        kq, kf = self.kappa_fixed(kappa)
        causal = torch.ones(n, n, dtype=torch.bool, device=self.dev).tril()
        acc = torch.zeros(n, self.KV, self.GQ, self.HD, dtype=torch.int64, device=self.dev)
        den = torch.zeros(n, self.KV, self.GQ, dtype=torch.int64, device=self.dev)
        if n * (1 << 16) * 65535 * 127 >= (1 << 53):
            raise OverflowError("attend: float64 sums no longer exact at this length")
        for j in range(self.KV):
            dots = (qc[:, j].to(torch.float64) @ kc[:, j].to(torch.float64).T)  # n,G,n
            x = dots.to(torch.int64) * kq[:, j, None, None]
            big = torch.iinfo(torch.int64).min // 4
            xm = torch.where(causal[:, None, :], x, torch.full_like(x, big))
            mx = xm.amax(dim=2, keepdim=True)
            d = torch.where(causal[:, None, :], mx - x, torch.zeros_like(x))
            w = self.exp2_weights(d, kf[:, j, None, None])
            w = torch.where(causal[:, None, :], w, torch.zeros_like(w))
            den[:, j] = w.sum(dim=2)
            ws = (w * sv[None, None, :, j]).to(torch.float64)
            acc[:, j] = (ws @ vc[:, j].to(torch.float64)).to(torch.int64)
        return acc, den

    def attend_float(self, q, k, v):
        """DIAGNOSTIC ONLY (not an op of the kernel): float32 softmax attention on the
        unquantised q, k, v after rope, causal, scale 1/sqrt(HD); ``[n, KV, G, HD]``."""
        n = q.shape[0]
        causal = torch.ones(n, n, dtype=torch.bool, device=self.dev).tril()
        out = torch.empty_like(q)
        for j in range(self.KV):
            sc = torch.einsum("pgc,tc->pgt", q[:, j], k[:, j]) / math.sqrt(self.HD)
            sc = sc.masked_fill(~causal[:, None, :], float("-inf"))
            out[:, j] = torch.einsum("pgt,tc->pgc", torch.softmax(sc, dim=-1), v[:, j])
        return out

    # .. the attention unit's arithmetic (DkEmulatorUnit, kernel afca140) ...............
    #: the unit's exponent table spa_core.exp_lut(16, 6): floor(2^16 2^(-i/64) + 1/2)
    UNIT_EXP_W, UNIT_EXP_F, UNIT_FY, UNIT_T = 16, 6, 8, 16

    def unit_lut(self) -> torch.Tensor:
        i = np.arange(1 << self.UNIT_EXP_F, dtype=np.float64)
        lut = np.floor((2.0 ** self.UNIT_EXP_W) * np.exp2(-i / (1 << self.UNIT_EXP_F))
                       + 0.5).astype(np.int64)
        return torch.from_numpy(lut).to(self.dev)

    def attend_unit(self, qc, kappa, kc, vc, sv):
        """``DkEmulatorUnit.attend`` batched over positions: for the frame of position
        ``p`` and KV head ``j``, the unit's ``spa_frame.attend_frame`` in dense mode on a
        tail-only image (no sink, no ranked pages) holding positions ``0 .. p``: the tail's
        raw pages of ``T = 16`` tokens in order; per page ``y = logit2(q . k, kappa_q, kf)``
        (``floor(s kappa_q / 2^(kf - 8))``), ``mb = ceil(max y / 256)`` per query, the
        running reference ``m`` raised to ``mb`` with ``acc, den`` floor-shifted by the
        rise, ``e = exp2_neg(y, m)`` from the 64-entry table (0 when ``(256 m - y) >> 8 >
        17``), ``acc += (e sv) . v``, ``den += sum e``. Shapes as :meth:`attend`."""
        n = qc.shape[0]
        T, FY, W = self.UNIT_T, self.UNIT_FY, self.UNIT_EXP_W
        lut = self.unit_lut()
        kq, kf = self.kappa_fixed(kappa)                         # [n, KV]
        acc = torch.zeros(n, self.KV, self.GQ, self.HD, dtype=torch.int64, device=self.dev)
        den = torch.zeros(n, self.KV, self.GQ, dtype=torch.int64, device=self.dev)
        pos = torch.arange(n, device=self.dev)
        n_pages = -(-n // T)
        for j in range(self.KV):
            s = (qc[:, j].to(torch.float64) @ kc[:, j].to(torch.float64).T).to(torch.int64)
            a = s * kq[:, j, None, None]                          # [n, G, n]
            sh = (kf[:, j] - FY)[:, None, None]
            y = torch.where(sh >= 0, a >> torch.clamp(sh, min=0), a << torch.clamp(-sh, min=0))
            m = torch.zeros(n, self.GQ, dtype=torch.int64, device=self.dev)
            aj = torch.zeros(n, self.GQ, self.HD, dtype=torch.int64, device=self.dev)
            dj = torch.zeros(n, self.GQ, dtype=torch.int64, device=self.dev)
            for b in range(n_pages):
                lo, hi = b * T, min((b + 1) * T, n)
                act = pos >= lo                                   # frames with this page
                if not bool(act.any()):
                    break
                yb = y[:, :, lo:hi]                               # [n, G, t]
                valid = (torch.arange(lo, hi, device=self.dev)[None, :] <= pos[:, None])
                vmask = valid[:, None, :]
                neg = torch.iinfo(torch.int64).min // 4
                ymax = torch.where(vmask, yb, torch.full_like(yb, neg)).amax(dim=2)
                mb = -((-ymax) >> FY)                             # ceil(ymax / 256)
                if b == 0:
                    m = torch.where(act[:, None], mb, m)
                else:
                    up = torch.where(act[:, None], torch.clamp(mb - m, min=0),
                                     torch.zeros_like(m))
                    aj = aj >> up[:, :, None]
                    dj = dj >> up
                    m = torch.where(act[:, None], torch.maximum(m, mb), m)
                u = (m[:, :, None] << FY) - yb
                u = torch.where(vmask, u, torch.zeros_like(u))
                if bool((u < 0).any()):
                    raise ValueError("unit attend: the reference is below a logit")
                nn_ = u >> FY
                ii = (u >> (FY - self.UNIT_EXP_F)) & ((1 << self.UNIT_EXP_F) - 1)
                e = torch.where(nn_ > W + 1, torch.zeros_like(u),
                                lut[ii] >> torch.clamp(nn_, max=63))
                e = torch.where(vmask, e, torch.zeros_like(e))
                es = (e * sv[lo:hi, j][None, None, :]).to(torch.float64)
                aj = aj + (es @ vc[lo:hi, j].to(torch.float64)).to(torch.int64)
                dj = dj + e.sum(dim=2)
            acc[:, j], den[:, j] = aj, dj
        return acc, den

    def attn_norm(self, acc, den, ly):
        t = ftz(self.sigma[ly][None, :, None] * ftz(self.f(1.0) / i2f(den)))
        return ftz(i2f(acc) * t[..., None])

    def sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        inside = (x >= -16) & (x < 16)
        xc = torch.where(inside, x, torch.zeros_like(x))
        u = ftz((xc + self.f(16.0)) * self.f(32.0))
        i = torch.clamp(torch.floor(u).to(torch.int64), max=1023)
        t = ftz(u - i.to(torch.float32))
        y0, y1 = self.sig[i], self.sig[i + 1]
        y = ftz(y0 + ftz(t * ftz(y1 - y0)))
        return torch.where(inside, y, torch.where(x < -16, torch.zeros_like(x),
                                                  torch.ones_like(x)))

    def swiglu(self, g, u):
        return ftz(ftz(g * self.sigmoid(g)) * u)

    def had(self, x: torch.Tensor, ly: int | None = None) -> torch.Tensor:
        """Contract 6.1 ``had`` (float), or with ``hq_f`` and a layer the fixed-point form,
        whose codes the next :meth:`act_quant` returns (``down_in_hadq``)."""
        if self.hq_f is not None and ly is not None:
            f = self.hq_f[ly].expand(x.shape[0])
            q, _ = hq_to_fixed(x, f, self.hq_w)
            self._hqp = (wht_int(q), f)
            return x
        return self.had_float(x)

    def had_float(self, x: torch.Tensor) -> torch.Tensor:
        n0, n = x.shape
        step = 1
        while step < n:
            y = x.reshape(n0, n // (2 * step), 2, step)
            a, b = y[:, :, 0], y[:, :, 1]
            x = torch.stack([ftz(a + b), ftz(a - b)], dim=2).reshape(n0, n)
            step *= 2
        return ftz(x * self.had_inv)

    # .. the sequence ...................................................................

    def forward(self, toks: np.ndarray, *, keep=None) -> dict:
        """Teacher-forced run over ``toks`` (one sequence, positions 0..n-1). Returns the
        logits (CPU float32) and, for ``keep = {"steps": S, "late": [(p, l), ...]}``, what
        :mod:`check_fast` compares."""
        dv = self.dev
        T = torch.from_numpy(np.asarray(toks, dtype=np.int64)).to(dv)
        n = T.shape[0]
        pos = torch.arange(n, device=dv)
        KV, GQ, HD = self.KV, self.GQ, self.HD
        keep = keep or {}
        S = int(keep.get("steps", 0))
        late = list(keep.get("late", []))
        rec: dict = {"block_in": [], "taps": {}, "late": {}}
        h = self.embed(T)
        stats = {"k_clip": 0, "k_total": 0, "sv_lo": 0, "sv_hi": 0, "sv_total": 0,
                 "sv_median": [], "k_abs_sum": 0.0, "k_small": 0, "k_max127": 0,
                 "k_clip_layer": [], "sv_clamp_layer": [], "per_layer": n * KV * HD,
                 "v_clip": 0}

        def tap(name, c, z=None):
            if S:
                rec["taps"].setdefault(name, []).append(c[:S].cpu().numpy())
                if z is not None:
                    rec["taps"].setdefault(name + "_z", []).append(z[:S].cpu().numpy())

        for ly in range(self.L):
            if S:
                rec["block_in"].append(h[:S].cpu().numpy())
            h_in = h
            c, z, s = self.act_quant(self.rmsnorm(h, self.gain[2 * ly]))
            tap("attn_in_quant", c, z)
            y = self.lin(f"qkv{ly}", c, z, s).view(n, KV, GQ + 2, HD)
            qk = self.rope(y[:, :, :GQ + 1], pos)
            q, k, v = qk[:, :, :GQ], qk[:, :, GQ], y[:, :, GQ + 1]
            kval = ftz(k * self.inv_s_k[ly][None])
            kr = torch.round(kval.to(torch.float64))
            stats["k_clip"] += int((kr.abs() > 127).sum()); stats["k_total"] += kr.numel()
            kc = torch.clamp(kr.to(torch.int64), -127, 127)
            vval, s_v = self.sym_quant(v, dims=(2,))
            vc = self.rint_clip(vval, -127, 127)
            stats["v_clip"] += int((torch.round(vval.to(torch.float64)).abs() > 127).sum())
            svval = ftz(s_v[..., 0] * self.inv_sigma[ly][None])
            svr = torch.round(svval.to(torch.float64))
            stats["sv_lo"] += int((svr < 1).sum()); stats["sv_hi"] += int((svr > 65535).sum())
            stats["sv_total"] += svr.numel()
            stats["sv_median"].append(float(svr.median()))
            sv = torch.clamp(svr.to(torch.int64), 1, 65535)
            qp = ftz(q * self.s_k[ly][None, :, None, :])
            qval, s_q = self.sym_quant(qp, dims=(2, 3))
            qc = self.rint_clip(qval, -127, 127)
            kappa = ftz(s_q[:, :, 0, 0] * self.kappa_c)
            tap("k_quant", kc); tap("v_quant", vc); tap("sv_quant", sv); tap("q_quant", qc)
            if self.kmax is not None:          # calibration: largest |k| per (l, j, c)
                self.kmax[ly] = torch.maximum(self.kmax[ly], k.abs().amax(dim=0))
                # and the largest per-token value scale s_v per (l, j)
                self.svmax[ly] = torch.maximum(self.svmax[ly], s_v[..., 0].amax(dim=0))
            stats["k_clip_layer"].append(int((kr.abs() > 127).sum()))
            stats["sv_clamp_layer"].append(int(((svr < 1) | (svr > 65535)).sum()))
            ka = kc.abs()
            stats["k_abs_sum"] += float(ka.sum()); stats["k_small"] += int((ka <= 3).sum())
            stats["k_max127"] += int((ka == 127).sum())
            if self.attn_mode == "float":     # diagnostic only (diag_attn.py), not the kernel
                o = self.attend_float(q, k, v).reshape(n, -1)
            elif self.attn_mode in ("deq", "deq_noclip"):   # diagnostics only (run_k8b.py)
                # the kernel's q/k/v/sv codes dequantised, then float32 softmax attention;
                # deq_noclip: the keys rounded at s_k but not clipped at +-127
                skl = self.s_k[ly].to(torch.float64)
                qd = (qc.to(torch.float64) * s_q.to(torch.float64)
                      / skl[None, :, None, :]).float()
                kk = kr if self.attn_mode == "deq_noclip" else kc.to(torch.float64)
                kd = (kk * skl[None]).float()
                vd = (vc.to(torch.float64) * (sv.to(torch.float64)
                      * self.sigma[ly][None].to(torch.float64))[..., None]).float()
                o = self.attend_float(qd, kd, vd).reshape(n, -1)
            elif self.attn_mode == "unit":     # DkEmulatorUnit (the attention unit's golden)
                acc, den = self.attend_unit(qc, kappa, kc, vc, sv)
                o = self.attn_norm(acc, den, ly).reshape(n, -1)
            else:
                acc, den = self.attend(qc, kappa, kc, vc, sv)
                o = self.attn_norm(acc, den, ly).reshape(n, -1)
            c, z, s = self.act_quant(o)
            tap("o_in_quant", c, z)
            x2 = ftz(h + self.lin(f"o{ly}", c, z, s))
            c, z, s = self.act_quant(self.rmsnorm(x2, self.gain[2 * ly + 1]))
            tap("mlp_in_quant", c, z)
            gu = self.lin(f"gu{ly}", c, z, s)
            a = self.swiglu(gu[:, 0::2], gu[:, 1::2])
            if self.hadamard:
                a = self.had(a, ly)
            c, z, s = self.act_quant(a)
            tap("down_in_quant", c, z)
            h = ftz(x2 + self.lin(f"down{ly}", c, z, s))
            for (p, l_) in late:
                if l_ == ly:
                    rec["late"][(p, l_)] = {
                        "h_in": h_in[p].cpu().numpy(), "h_out": h[p].cpu().numpy(),
                        "k_hist": kc[:p].cpu().numpy(), "v_hist": vc[:p].cpu().numpy(),
                        "sv_hist": sv[:p].cpu().numpy(), "k_new": kc[p].cpu().numpy(),
                        "v_new": vc[p].cpu().numpy(), "sv_new": sv[p].cpu().numpy()}
        if S:
            rec["block_in"].append(h[:S].cpu().numpy())
        c, z, s = self.act_quant(self.rmsnorm(h, self.gain[2 * self.L]))
        tap("head_in_quant", c, z)
        logits = self.head_lin(c, z, s)
        rec["logits"] = logits.cpu().numpy()
        if late:
            rec["h_final"] = h.cpu().numpy()
        stats["sv_median"] = float(np.median(stats["sv_median"]))
        rec["stats"] = stats
        return rec


def argmax_c30(logits: torch.Tensor) -> torch.Tensor:
    """C30 on rows: monotonic key of the float32 bits, lower id on equal keys."""
    u = logits.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where((u >> 31) == 1, 0xFFFFFFFF - u, u | 0x80000000)
    return key.argmax(dim=-1)   # torch returns the first maximum


__all__ = ["Fast", "NonFinite", "argmax_c30", "ftz", "i2f"]
