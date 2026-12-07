"""``write_kv_image`` in torch, on the tensors' device (the GPU in a model run): the same
bytes as ``units.spa_frame.write_kv_image``, which stays the reference (NumPy, pinned by
the engine study). The layout and every rule are that function's; this one only builds
all pages at once instead of one page at a time, then moves the image to the host once.

``write_kv_image_torch(keys, values, sv16, pages, cent, boundary=, sink=, levels=, repr=,
params=)`` takes integer tensors (any integer or float dtype holding integers) and returns
a ``spa_frame.KVImage`` whose ``data`` equals the reference's byte for byte (tests:
``studies/tests/test_spa_image_torch.py``, random and real images)."""

from __future__ import annotations

from typing import Any

import torch

from . import spa_frame as sf
from .spa_core import QMAX, REPRS


def _byte(x: torch.Tensor, repr: str) -> torch.Tensor:  # noqa: A002
    if repr == "twos":
        return x & 0xFF
    return ((x < 0).long() << 7) | x.abs()


def _planes(codes: torch.Tensor) -> torch.Tensor:
    """``(P, T, D)`` stored bytes -> ``(P, 4, T D / 4)`` uint8: the four 2-bit planes of
    every page, MSB plane first, channel ``e`` of a token at bits ``2 (e % 4)`` of byte
    ``e // 4`` (``spa_frame._planes``)."""
    p, t, d = codes.shape
    flat = codes.reshape(p, t * d // 4, 4)  # token-major, 4 channels per byte
    sh = torch.arange(4, device=codes.device) * 2
    out = [(((flat >> (6 - 2 * j)) & 3) << sh).sum(-1) for j in range(4)]
    return torch.stack(out, 1).to(torch.uint8)


def _u16(x: torch.Tensor) -> torch.Tensor:
    """``(..., n)`` values 0..65535 -> ``(..., 2 n)`` little-endian bytes."""
    return torch.stack([x & 0xFF, (x >> 8) & 0xFF], -1).reshape(
        *x.shape[:-1], 2 * x.shape[-1]).to(torch.uint8)


def _i8(x: torch.Tensor) -> torch.Tensor:
    return (x & 0xFF).to(torch.uint8)


def write_kv_image_torch(keys: Any, values: Any, sv16: Any, pages: Any, cent: Any, *,
                         boundary: int, sink: bool = True, levels: bool = True,
                         repr: str = "signmag",  # noqa: A002
                         params: sf.FrameParams | None = None,
                         device: Any = None) -> sf.KVImage:
    """The byte-exact resident image of one KV head (``spa_frame.write_kv_image``: the
    same arguments and checks), built with torch on ``device`` (default: the keys')."""
    prm = params or sf.FrameParams()
    t, d = prm.t, prm.d
    dev = device if device is not None else (keys.device if torch.is_tensor(keys) else "cpu")

    def as_long(x: Any) -> torch.Tensor:
        return torch.as_tensor(x, device=dev).long()

    k, v, sv = as_long(keys), as_long(values), as_long(sv16)
    pg = as_long(pages).reshape(-1, t)
    ce = as_long(cent).reshape(-1, d)
    s = k.shape[0]
    if tuple(k.shape) != (s, d) or tuple(v.shape) != (s, d) or tuple(sv.shape) != (s,):
        raise ValueError(f"keys, values ({s}, {d}); sv16 ({s},)")
    amax = max(int(k.abs().max()) if k.numel() else 0, int(v.abs().max()) if v.numel() else 0,
               int(ce.abs().max()) if ce.numel() else 0)
    if amax > QMAX:
        raise ValueError("keys, values and centroids are symmetric int8")
    if sv.numel() and (int(sv.min()) < 1 or int(sv.max()) > 65535):
        raise ValueError("sv16 in 1 .. 65535")
    if repr not in REPRS:
        raise ValueError(f"repr one of {REPRS}")
    p = pg.shape[0]
    if ce.shape[0] != p or not torch.equal(
            pg.reshape(-1).sort().values, torch.arange(boundary, device=dev)):
        raise ValueError("the pages hold every token before the boundary once; one "
                         "centroid per page")
    if sink and (p == 0 or not torch.equal(pg[0], torch.arange(t, device=dev))):
        raise ValueError("the sink page is page 0, tokens 0 .. T-1 in order")
    if not 0 <= boundary <= s:
        raise ValueError("0 <= boundary <= S")
    # clustered pages, all at once
    kk, vv = k[pg], v[pg]  # (P, T, D)
    hs = prm.hdr_stride
    hdr = torch.zeros(p, hs, dtype=torch.uint8, device=dev)
    hdr[:, :2 * t] = _u16(sv[pg])
    if levels:
        lo, hi = kk.amin(1, keepdim=True), kk.amax(1, keepdim=True)  # (P, 1, D)
        r = hi - lo
        codes = torch.where(r > 0, torch.div((kk - lo) * 510 + r, (2 * r).clamp_min(1),
                                             rounding_mode="floor"), torch.zeros_like(kk))
        hdr[:, 2 * t:2 * t + d] = _i8(lo[:, 0])
        hdr[:, 2 * t + d:2 * t + 2 * d] = _i8(hi[:, 0])
    else:
        codes = _byte(kk, repr)
    kreg = _planes(codes).reshape(-1)
    vreg = _planes(_byte(vv, repr)).reshape(-1)
    # raw pages: the sink page, then the tail from the boundary in pages of T
    pos_first = ([0] if sink else []) + list(range(boundary, s, t))
    npos = len(pos_first)
    rs = prm.raw_stride
    raw = torch.zeros(npos, rs, dtype=torch.uint8, device=dev)
    if npos:
        tok = torch.as_tensor(pos_first, device=dev)[:, None] + torch.arange(t, device=dev)
        ok = tok < s
        tk = tok.clamp_max(max(s - 1, 0))
        z = torch.zeros((), dtype=torch.long, device=dev)
        rsv = torch.where(ok, sv[tk], z)
        rk = torch.where(ok[..., None], k[tk], z)
        rv = torch.where(ok[..., None], v[tk], z)
        raw[:, :2 * t] = _u16(rsv)
        raw[:, 2 * t:2 * t + t * d] = _i8(rk).reshape(npos, -1)
        raw[:, 2 * t + t * d:2 * t + 2 * t * d] = _i8(rv).reshape(npos, -1)
    blobs = (("CENT", _i8(ce).reshape(-1), d), ("HDR", hdr.reshape(-1), hs),
             ("KEY", kreg, prm.page_planes), ("VAL", vreg, prm.page_planes),
             ("POS", raw.reshape(-1), rs))
    regions: dict[str, tuple[int, int, int]] = {}
    end = 0
    for name, blob, stride in blobs:
        base = sf._up(end, sf.REGION_ALIGN)
        regions[name] = (base, int(blob.numel()), stride)
        end = base + int(blob.numel())
    data = torch.zeros(end, dtype=torch.uint8, device=dev)
    for name, blob, _ in blobs:
        base, n, _ = regions[name]
        data[base:base + n] = blob
    host = data.cpu().numpy().tobytes()
    return sf.KVImage(host, regions, pg.cpu().numpy(), pos_first, int(boundary), s,
                      bool(sink), bool(levels), repr, prm)


__all__ = ["write_kv_image_torch"]
