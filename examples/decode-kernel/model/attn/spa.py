"""Golden model of the precision-scaled packed-page attention unit (contract.md), one
function per planned hardware module or stage, in plain integers.

Written from the contract's definitions, independently of the injector's
``torch_model_injector.units.scaled_page`` (vectorised NumPy and torch, used by the
accuracy experiment); ``test_spa.py`` checks that the two agree exhaustively on the
element arithmetic and on seeded frames, so the accuracy numbers and the future hardware
rest on one arithmetic. Phase 1 covers the arithmetic stages; the frame and beat packing
functions the module plan names (``parse_frame``, ``out_words``, ``phases``) come with
their modules in phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence

from config import PARAMS

TWOS, SIGNMAG = 0, 1
TWO_PASS, ONLINE, FIXED_REF = 0, 1, 2


def params(**override: int) -> dict[str, int]:
    """The run's parameters (config.PARAMS after overrides), with test overrides."""
    p = dict(PARAMS)
    p.update(override)
    return p


# --------------------------------------------------------------------------- spa_slice
def pad_value(bits: int, pad_pct: int) -> int:
    """The adjustment value in the ``8 - bits`` dropped low bits."""
    return (pad_pct * ((1 << (8 - bits)) - 1)) // 100


def stored_byte(x: int, repr_: int) -> int:
    """The byte written for an int8 element ``x`` in ``[-127, 127]``."""
    if not -127 <= x <= 127:
        raise ValueError("elements are symmetric int8")
    if repr_ == TWOS:
        return x & 0xFF
    return (0x80 if x < 0 else 0) | abs(x)


def slices(x: int, repr_: int) -> list[int]:
    """The four 2-bit slices of an element, most significant first."""
    b = stored_byte(x, repr_)
    return [(b >> (6 - 2 * j)) & 3 for j in range(4)]


def reconstruct(sl: Sequence[int], bits: int, repr_: int, pad_pct: int, zf: int) -> int:
    """The element as read from its first ``bits / 2`` slices (contract section 1)."""
    k = 8 - bits
    hi = 0
    for j in range(bits // 2):
        hi |= sl[j] << (6 - 2 * j)
    if repr_ == TWOS:
        val = hi - 256 if hi & 0x80 else hi  # = (x >> k) << k
        if bits == 8:
            return val
        if zf and val in (0, -(1 << k)):
            return 0
        return val + pad_value(bits, pad_pct)
    mag = hi & 0x7F
    sign = -1 if hi & 0x80 else 1
    if bits == 8:
        return sign * mag
    if zf and mag == 0:
        return 0
    return sign * (mag + pad_value(bits, pad_pct))


def level_code(x: int, lo: int, hi: int) -> int:
    """Option ``key_levels = page`` (contract section 1, amendment 2026-11-21): the
    unsigned byte stored for a key ``x`` of a channel whose page minimum and maximum are
    ``lo <= x <= hi``."""
    if not -127 <= lo <= x <= hi <= 127:
        raise ValueError("lo <= x <= hi, symmetric int8")
    r = hi - lo
    return ((x - lo) * 510 + r) // (2 * r) if r else 0


def code_slices(c: int) -> list[int]:
    """The four 2-bit slices of a stored unsigned byte, most significant first."""
    return [(c >> (6 - 2 * j)) & 3 for j in range(4)]


def level_reconstruct(sl: Sequence[int], bits: int, lo: int, hi: int, pad_pct: int) -> int:
    """A page-local key as read from its first ``bits / 2`` slices."""
    c = 0
    for j in range(bits // 2):
        c |= sl[j] << (6 - 2 * j)
    lv = c + (pad_value(bits, pad_pct) if bits < 8 else 0)
    return lo + ((hi - lo) * lv * 2 + 255) // 510


# --------------------------------------------------------------------------- spa_meta_dot
def block_score(q: Sequence[int], mins: Sequence[int], maxs: Sequence[int]) -> int:
    """Quest's bound of one page: ``sum_c max(q_c max_c, q_c min_c)``."""
    return sum(max(a * hi, a * lo) for a, lo, hi in zip(q, mins, maxs, strict=True))


# --------------------------------------------------------------------------- spa_rank
def tiers_of_pages(scores: Sequence[int], tiers: Sequence[tuple[int, int]]) -> list[int]:
    """Bits each candidate page is read at: rank by descending score, ties to the lower
    index; ``tiers`` = ``[(8, n8), (6, n6), ...]``; 0 = not read."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    bits = [0] * len(scores)
    r = 0
    for b, n in tiers:
        for i in order[r:r + n]:
            bits[i] = b
        r += n
    return bits


# --------------------------------------------------------------------------- spa_reqs
def page_requests(base: int, bits: int, p: dict[str, int], scales_in_page: bool = True
                  ) -> list[tuple[int, int]]:
    """``(byte address, bytes)`` of the requests reading one page at ``bits``: the scales
    (unless they live in the metadata entry) and ``bits / 2`` slices, one contiguous range
    cut at multiples of ``BURST_BYTES`` (so no request exceeds 16 beats), never across 4 KiB."""
    end = base + (2 * p["T"] if scales_in_page else 0) + (bits // 2) * p["SLICE_BYTES"]
    out = []
    a = base
    while a < end:
        nxt = min(end, (a // p["BURST_BYTES"] + 1) * p["BURST_BYTES"], (a // 4096 + 1) * 4096)
        out.append((a, nxt - a))
        a = nxt
    return out


# --------------------------------------------------------------------------- spa_exp
def exp_table(w: int, f: int) -> list[int]:
    """``round(2**w * 2**(-i / 2**f))`` for ``i < 2**f``, by exact integer rounding of the
    float value (the table is a constant of the hardware)."""
    return [int((2.0 ** w) * 2.0 ** (-i / (1 << f)) + 0.5) for i in range(1 << f)]


def logit2(s: int, kappa_q: int, kf: int, fy: int) -> int:
    """``floor(s kappa_q / 2**(kf - fy))``."""
    a = s * kappa_q
    return a >> (kf - fy) if kf >= fy else a << (fy - kf)


def ceil_ref(y: int, fy: int) -> int:
    """The integer reference ``ceil(y / 2**fy)``."""
    return -((-y) >> fy)


def exp2_neg(y: int, m: int, p: dict[str, int]) -> int:
    """``2**(y / 2**FY - m)`` as ``table[i] >> n``."""
    u = (m << p["FY"]) - y
    if u < 0:
        raise ValueError("the reference is below a logit")
    n = u >> p["FY"]
    i = (u >> (p["FY"] - p["EXP_F"])) & ((1 << p["EXP_F"]) - 1)
    return 0 if n > p["EXP_W"] + 1 else exp_table(p["EXP_W"], p["EXP_F"])[i] >> n


# --------------------------------------------------------------------------- spa_acc
def accumulate(entries: Sequence[Sequence[tuple[int, int, Sequence[int]]]], kappa_q: int,
               kf: int, form: int, p: dict[str, int], ref: int | None = None
               ) -> tuple[list[int], int]:
    """One query over its pages in processing order: ``entries[e]`` = the ``(score, sv,
    values)`` of the tokens of entry ``e``. Returns ``(acc, den)``."""
    fy = p["FY"]
    flat = [t for e in entries for t in e]
    d = len(flat[0][2])
    if form in (TWO_PASS, FIXED_REF):
        m = ceil_ref(max(logit2(s, kappa_q, kf, fy) for s, _, _ in flat), fy) \
            if form == TWO_PASS else int(ref)  # type: ignore[arg-type]
        acc = [0] * d
        den = 0
        for s, sv, v in flat:
            e = exp2_neg(logit2(s, kappa_q, kf, fy), m, p)
            den += e
            for c in range(d):
                acc[c] += e * sv * v[c]
        return acc, den
    acc = [0] * d
    den = 0
    m = None
    for entry in entries:
        if not entry:
            continue
        mb = ceil_ref(max(logit2(s, kappa_q, kf, fy) for s, _, _ in entry), fy)
        if m is None:
            m = mb
        elif mb > m:
            acc = [a >> (mb - m) for a in acc]
            den >>= mb - m
            m = mb
        for s, sv, v in entry:
            e = exp2_neg(logit2(s, kappa_q, kf, fy), m, p)
            den += e
            for c in range(d):
                acc[c] += e * sv * v[c]
    return acc, den
