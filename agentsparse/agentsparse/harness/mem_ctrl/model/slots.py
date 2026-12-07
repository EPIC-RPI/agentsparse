"""Golden models of the slot baselines (``rtl/mc_req_pass.sv``, ``rtl/mc_rd_pass.sv``) and
of the request-slot unit ``rtl/mc_req_dedup.sv``."""

from __future__ import annotations

Tx = tuple[int, int, bool]  # (transaction address, tag, last)


def req_pass(txs: list[Tx], cfg: int = 0) -> list[tuple[int, int, bool, bool]]:
    """Every transaction unchanged and fetched: ``(addr, tag, last, reuse=False)``."""
    return [(a, t, last, False) for a, t, last in txs]


def req_dedup(txs: list[Tx], cfg: int) -> list[tuple[int, int, bool, bool]]:
    """With ``cfg`` bit 0 set, a transaction to the address of the one just before it is
    marked reuse (not fetched; the return path repeats the previous beat)."""
    out, prev = [], None
    for a, t, last in txs:
        out.append((a, t, last, bool(cfg & 1) and prev == a))
        prev = a
    return out


def rd_pass(beat: bytes, cfg: int = 0) -> bytes:
    """A read beat unchanged."""
    return beat
