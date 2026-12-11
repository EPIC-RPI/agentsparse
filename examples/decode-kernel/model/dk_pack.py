"""The toy's packer: logical tensors to the byte images the kernel reads (contract.md
sections 3.3, 3.4, 3.6, 3.7). A stand-in for the framework's packer (the kernel study's question log, F7: none
exists); the stand-in kernel reads only these bytes.

- ``w_port[k]``, ``k < P``: for each layer the matrices qkv, o, gu, down, then the head;
  row ``r`` of a matrix on port ``r % P`` as local row ``r // P``, rows padded with zero
  rows (header ``pad = 1``) to a multiple of ``P``; each row a header word, its mantissa
  words and its code words (head rows: header with ``m_row``, hi words, lo words);
- ``emb``: per token a header word (``[15:0] m``, ``[23:16] e``) then ``D_MODEL`` int8;
- ``rope``, ``gains``: float32 rows (``rope`` the whole table, row ``p`` position ``p``; a call
  uploads its rows from ``pos0``, :func:`rope_rows`); ``kvtab``: per (layer, KV head) 3.7's entry;
- ``sig_rom``: the sigmoid table (PROPOSED P3), a ROM of the kernel, as float32;
- ``kv{l}_{j}`` (:func:`pack_kv`, ``HEAD_DIM`` a multiple of 32 only): the raw-page tail of
  layer ``l``, KV head ``j`` holding the prompt state's history from ``tail_base = 0``,
  with room for the call's appends (`model/dk_kv.py`; the dense attention of R1 reads
  every token from the tail, so the image has no compressed pages, sink or boundary);
- for a sparse call (:func:`pack_kv_paged`, the kernel study's question log, N10): ``kv_{j}`` holds each layer's
  prompt image, positional pages behind the sink with mean-key centroids and the raw tail
  from the boundary, and kvtab the paged descriptor templates with the call's tiers.

Every float table is refused when it holds a subnormal or non-finite value (contract 6.1
as revised in R1b: no op ever sees a subnormal input).
"""

from __future__ import annotations

import struct

import numpy as np

import dk_config as C
import dk_kv

MAGIC_ROW = 0xD4C1
WORD = 32                       # bytes per 256-bit beat


def _word(value: int) -> bytes:
    return int(value).to_bytes(WORD, "little")


def header(row: int, e: int, matrix: int, layer: int, *, d_in: int, pad: bool = False,
           head: bool = False, m_row: int = 0) -> bytes:
    v = (row & 0xFFFFFFFF) | ((e & 0xFF) << 32) | ((matrix & 0xFF) << 40) | \
        ((layer & 0xFF) << 48) | (int(pad) << 56) | (int(head) << 57) | \
        ((m_row & 0xFFFF) << 64) | (MAGIC_ROW << 80) | ((d_in & 0xFFFF) << 96)
    return _word(v)


def nibble_words(codes: np.ndarray) -> bytes:
    """64 nibbles a word, column ``c`` at bits ``4 (c % 64)`` of word ``c // 64``."""
    n = np.asarray(codes, dtype=np.int64) & 0xF
    pairs = (n[0::2] | (n[1::2] << 4)).astype(np.uint8)
    return pairs.tobytes()


def mantissa_words(m: np.ndarray, cfg) -> bytes:
    groups = len(m)
    nwords = -(-groups * cfg.M_W // cfg.BEAT_W)
    buf = np.zeros(nwords * WORD // 2, dtype="<u2")
    buf[:groups] = m
    return buf.tobytes()


def block_row(cfg, name: str, layer: int, r: int, w, m, e) -> bytes:
    return header(r, int(e[r]), C.MATRIX[name], layer, d_in=w.shape[1]) + \
        mantissa_words(m[r], cfg) + nibble_words(w[r])


def head_row(cfg, r: int, hi, lo, m, e, pad: bool) -> bytes:
    L, D = cfg.L, cfg.D_MODEL
    if pad:
        return header(r, 0, C.MATRIX["head"], L, d_in=D, pad=True, head=True) + bytes(D)
    return header(r, int(e[r]), C.MATRIX["head"], L, d_in=D, head=True,
                  m_row=int(m[r])) + nibble_words(hi[r]) + nibble_words(lo[r])


MAGIC_XQ = 0x58510001


def xq_words(codes, z: int, *, site: int, a4: bool = False, s_x_bits: int = 0,
             n: int | None = None, magic: int = MAGIC_XQ) -> list[int]:
    """The activation stream S8 (contract 3.2) of one quantised vector, as 256-bit word
    values: the header word (``[31:0] s_x`` bits, ``[39:32] z``, ``[40] a4``, ``[63:48]
    site``, ``[95:64] n``, ``[127:96] magic``), then ``ceil(n / 32)`` data words, code
    ``c`` at bits ``8 (c % 32)`` of data word ``c // 32``, the last word zero-padded. The
    site is the matrix the vector feeds (site ``s`` feeds matrix ``s`` of
    ``dk_config.MATRIX``). ``n`` and ``magic`` may be given to build a malformed frame
    (tests). The ``lin4`` study vendors this function."""
    c = [int(x) for x in codes]
    if any(not 0 <= x <= 255 for x in c) or (a4 and any(x > 15 for x in c)):
        raise ValueError("xq_words: a code outside its width")
    n = len(c) if n is None else int(n)
    words = [(s_x_bits & 0xFFFFFFFF) | ((z & 0xFF) << 32) | (int(bool(a4)) << 40)
             | ((site & 0xFFFF) << 48) | ((n & 0xFFFFFFFF) << 64)
             | ((magic & 0xFFFFFFFF) << 96)]
    per = WORD                                    # 32 one-byte codes a 256-bit word
    for i in range(0, len(c), per):
        words.append(int.from_bytes(bytes(c[i:i + per]), "little"))
    return words


def _no_subnormal(name: str, a: np.ndarray) -> None:
    a = np.asarray(a, dtype=np.float32)
    bad = (~np.isfinite(a)) | ((a != 0) & (np.abs(a) < np.float32(2.0 ** -126)))
    if np.any(bad):
        raise ValueError(f"packer: table {name} holds a subnormal or non-finite value "
                         f"at {np.argwhere(bad)[0].tolist()}")


#: the attention unit's descriptor (`spa_frame.DESC_FIELDS`, TIER_OFFSET, the flag bits)
DESC_FIELDS = (("cent_base", "I", 0), ("hdr_base", "I", 4), ("key_base", "I", 8),
               ("val_base", "I", 12), ("sink_base", "I", 16), ("tail_base", "I", 20),
               ("page_first", "H", 24), ("n_cand", "H", 26), ("n_tail", "H", 28),
               ("kappa_q", "H", 30), ("kf", "b", 32), ("g", "B", 33), ("flags", "B", 34),
               ("n_tiers", "B", 35))
DESC_TIER_OFFSET = 36
F_DENSE, F_SINK, F_LEVELS, F_SIGNMAG = 1, 2, 4, 8
PORT_TAG_LSB = 28                       # C10: the K/V port in address bits 30:28


def stride_of(nbytes: int) -> int:
    """``nbytes`` rounded up to a multiple of 4 KiB that is not a multiple of 16 KiB (the
    rule of ``KV_IMG_STRIDE``, contract 3.5)."""
    s = -(-nbytes // 4096) * 4096
    return s + 4096 if s % 16384 == 0 else s


def kv_img_stride(cfg, capacity: int) -> int:
    """``KV_IMG_STRIDE`` (contract 3.5): the bytes of one (layer, KV head) image, here the raw
    tail holding ``capacity`` tokens, rounded up to a multiple of 4 KiB that is not a
    multiple of 16 KiB."""
    return stride_of(-(-capacity // cfg.T) * cfg.RAW_PAGE)


def kv_desc(cfg, layer: int, j: int, n_prompt: int, stride: int) -> bytes:
    """The descriptor template ``kv_desc[l, j]`` (contract 3.5 "Frames", 3.7): the unit's
    descriptor of the first decode row (position ``n_prompt``) on the image the packer
    writes, every token in the raw tail (no pages, no sink): every region base the image's
    absolute base ``l * KV_IMG_STRIDE`` with the port tag ``j`` in bits 30:28 (C10),
    ``n_tail = n_prompt + 1`` (the current token included, C7), no candidates, one tier
    ``(4, 4, 0)``, flags DENSE, LEVELS, SIGNMAG (the unit's ``KVImage.descriptor`` of
    ``write_kv_image(boundary = 0, sink = False)``); ``kappa_q``, ``kf`` 0 and ``g = G_Q``
    (``d_qkv`` sets the step's ``n_tail``, ``kappa_q`` and ``kf``)."""
    base = layer * stride | j << PORT_TAG_LSB
    vals = {"cent_base": base, "hdr_base": base, "key_base": base, "val_base": base,
            "sink_base": base, "tail_base": base, "page_first": 0, "n_cand": 0,
            "n_tail": n_prompt + 1, "kappa_q": 0, "kf": 0, "g": cfg.G_Q,
            "flags": F_DENSE | F_LEVELS | F_SIGNMAG, "n_tiers": 1}
    buf = bytearray(64)
    for name, code, off in DESC_FIELDS:
        struct.pack_into("<" + code, buf, off, vals[name])
    struct.pack_into("<BBH", buf, DESC_TIER_OFFSET, 4, 4, 0)
    return bytes(buf)


def kv_ports(history: np.ndarray, cfg, capacity: int) -> tuple[dict[str, bytes], int]:
    """The ``N_KV`` K/V port buffers ``kv_{j}`` (contract 2.1, 3.5) and ``kv_bytes``: port
    ``j`` holds layer ``l``'s image at ``base(l) = l * KV_IMG_STRIDE``, each the raw tail of
    ``history[l, :, j]`` with room for ``capacity`` tokens (the image the descriptor
    templates :func:`kv_desc` describe); ``kv_bytes = L * KV_IMG_STRIDE`` (a review
    B2)."""
    stride = kv_img_stride(cfg, capacity)
    out = {}
    for j in range(cfg.N_KV):
        buf = bytearray(cfg.L * stride)
        for ly in range(cfg.L):
            tail = dk_kv.pack_tail(history[ly, :, j], cfg.T, cfg.HEAD_DIM, capacity)
            buf[ly * stride:ly * stride + len(tail)] = tail
        out[f"kv_{j}"] = bytes(buf)
    return out, cfg.L * stride


def pack_kv(history: np.ndarray, cfg, capacity: int,
            kvtab: bytes | None = None) -> dict[str, bytes]:
    """The K/V tails ``kv{l}_{j}`` of a prompt state's history ``[L, n, N_KV, 1 + 2 HD]``;
    with ``kvtab``, also that image with each entry's descriptor template (bytes 0..63,
    :func:`kv_desc`, a review) and its 32 free bytes set to the held-beat seed of its prompt
    (contract 3.7 as revised K1)."""
    out = {}
    tab = bytearray(kvtab) if kvtab is not None else None
    stride = kv_img_stride(cfg, capacity)
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            out[f"kv{ly}_{j}"] = bytes(dk_kv.pack_tail(history[ly, :, j], cfg.T,
                                                       cfg.HEAD_DIM, capacity))
            if tab is not None:
                e0 = (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE
                tab[e0:e0 + 64] = kv_desc(cfg, ly, j, history.shape[1], stride)
                o = e0 + 96 + 8 * cfg.HEAD_DIM
                tab[o:o + 32] = dk_kv.prompt_seed(history[ly, :, j], cfg.T)
    if tab is not None:
        out["kvtab"] = bytes(tab)
    return out


# .. the prompt image of a sparse call (the kernel study's question log, N10, contract 3.5 "Sparse calls") .......

#: positional pages behind a boundary that is a multiple of SEGMENT, fixed at prefill
SEGMENT = 64
#: the unit's limit on ranked candidates (dk-attn config N_CAND_MAX)
N_CAND_MAX = 4096
#: named page budgets (tiers static per call, C28): (key bits, value bits, pages) by rank
BUDGETS = {"B35": ((8, 8, 8), (4, 4, 27)), "B70": ((8, 8, 16), (4, 4, 54)),
           "B140": ((8, 8, 32), (4, 4, 108))}


def sparse_boundary(n_prompt: int) -> int:
    """The first tail token of a sparse call's image: ``64 floor((N - 1) / 64)`` for a
    prompt of ``N`` tokens, fixed at prefill (the tail then grows raw). The sink page needs
    at least one 64-token segment, so ``N`` must exceed 64."""
    b = SEGMENT * ((int(n_prompt) - 1) // SEGMENT)
    if b < SEGMENT:
        raise ValueError(f"a sparse call needs a prompt of more than {SEGMENT} tokens "
                         f"(got {n_prompt})")
    return b


def page_centroids(k: np.ndarray, pages: np.ndarray) -> np.ndarray:
    """The int8 centroids of positional ``pages`` (token indices ``(P, T)``) over the int8
    keys ``k`` of one (layer, KV head): each page's mean key, quantised with one symmetric
    scale for the image (``absmax / 127`` over every page, the sink's included; 1 for all
    zeros), rounded half to even. This is the rule the attention unit's RTL bench was run
    on (`dk-attn` ``model/dk_frames.py::centroids``), the injector's
    ``scaled_page.centroid_int8`` with the key scales already folded (keys are codes)."""
    x = np.asarray(k, dtype=np.int64)[np.asarray(pages)].astype(np.float64).mean(axis=1)
    amax = float(np.abs(x).max()) if x.size else 0.0
    scale = amax / 127 if amax > 0 else 1.0
    return np.clip(np.round(x / scale), -127, 127).astype(np.int64)


def kv_image(words: np.ndarray, cfg):
    """The unit's image (``spa_frame.KVImage``) of one (layer, KV head) prompt of ``N``
    tokens (``words`` ``(N, 1 + 2 HEAD_DIM)``, ``[sv, k, v]``): the tokens before
    :func:`sparse_boundary` in positional pages of ``T`` consecutive tokens with
    :func:`page_centroids`, page 0 the sink, the rest in the raw tail; ``write_kv_image``
    with ``sink``, ``levels``, ``signmag`` at ``FrameParams(T, HEAD_DIM)`` (C22)."""
    sf = _unit_frame()
    w = np.asarray(words, dtype=np.int64)
    hd, t = cfg.HEAD_DIM, cfg.T
    b = sparse_boundary(len(w))
    pages = np.arange(b).reshape(-1, t)
    k = w[:, 1:1 + hd]
    return sf.write_kv_image(k, w[:, 1 + hd:], w[:, 0], pages, page_centroids(k, pages),
                             boundary=b, sink=True, levels=True, repr="signmag",
                             params=sf.FrameParams(t=t, d=hd))


def kv_image_extent(img, cfg, capacity: int) -> int:
    """The bytes the image of ``img`` needs with room for ``capacity`` tokens in all: its
    regions, then the tail's raw pages up to token ``capacity - 1``."""
    if capacity < img.tokens:
        raise ValueError("capacity below the prompt")
    tail = -(-(capacity - img.boundary) // cfg.T) * cfg.RAW_PAGE
    return max(len(img.data), img.tail_base + tail)


def check_tiers(tiers) -> tuple[tuple[int, int, int], ...]:
    """A call's tier table (C28): one to four ``(key bits, value bits, pages)``, bits from
    the unit's ``(8, 6, 4, 2)``, pages u16."""
    tt = tuple(tuple(int(x) for x in t) for t in tiers)
    if not 1 <= len(tt) <= 4 or any(len(t) != 3 or t[0] not in (8, 6, 4, 2)
                                    or t[1] not in (8, 6, 4, 2) or not 0 <= t[2] < 1 << 16
                                    for t in tt):
        raise ValueError(f"tiers {tiers!r}: one to four (kb, vb, n), bits 8/6/4/2, n u16")
    return tt


def kv_desc_paged(img, cfg, layer: int, j: int, stride: int, tiers) -> bytes:
    """The descriptor template ``kv_desc[l, j]`` of a sparse call: the unit's
    ``KVImage.descriptor`` of the first decode row (position ``N``, the image's prompt
    length) on the prompt image, every region base plus ``base(l) = l * stride`` with the
    port tag ``j`` in bits 30:28 (C10): ``page_first = 1``, ``n_cand = P - 1``, ``n_tail =
    N + 1 - boundary``, the call's tiers, flags SINK, LEVELS, SIGNMAG (not DENSE);
    ``kappa_q``, ``kf`` 0 and ``g = G_Q`` (``d_qkv`` sets the step's ``n_tail``,
    ``kappa_q`` and ``kf``). ``tail_base`` is ``base(POS) + 2,080``."""
    d = img.descriptor(img.tokens - 1, check_tiers(tiers), 0, 0, cfg.G_Q, dense=False)
    base = layer * stride
    vals = {"cent_base": d.cent_base, "hdr_base": d.hdr_base, "key_base": d.key_base,
            "val_base": d.val_base, "sink_base": d.sink_base, "tail_base": d.tail_base}
    vals = {k: (v + base) | j << PORT_TAG_LSB for k, v in vals.items()}
    vals.update(page_first=d.page_first, n_cand=d.n_cand, n_tail=d.n_tail + 1, kappa_q=0,
                kf=0, g=cfg.G_Q, flags=F_SINK | F_LEVELS | F_SIGNMAG, n_tiers=len(d.tiers))
    buf = bytearray(64)
    for name, code, off in DESC_FIELDS:
        struct.pack_into("<" + code, buf, off, vals[name])
    for i, (kb, vb, n) in enumerate(d.tiers):
        struct.pack_into("<BBH", buf, DESC_TIER_OFFSET + 4 * i, kb, vb, n)
    return bytes(buf)


def pack_kv_paged(history: np.ndarray, cfg, capacity: int, tiers,
                  kvtab: bytes) -> tuple[dict[str, bytes], int]:
    """A sparse call's K/V buffers from a prompt state's history ``[L, N, N_KV, 1 + 2 HD]``:
    ``kv_{j}`` (port ``j``: layer ``l``'s prompt image :func:`kv_image` at ``base(l) = l *
    KV_IMG_STRIDE``, with room for ``capacity`` tokens), ``kvtab`` with each entry's
    template :func:`kv_desc_paged` (bytes 0..63) and held-beat seed (the ``sv`` beat of the
    prompt's partial last tail page, as :func:`pack_kv`: the boundary is a multiple of
    ``T``, so a token's slot is its position mod ``T`` in both images); and ``kv_bytes =
    L * KV_IMG_STRIDE``, the stride from the whole image (:func:`kv_image_extent`)."""
    L, nkv = history.shape[0], history.shape[2]
    imgs = {(ly, j): kv_image(history[ly, :, j], cfg) for ly in range(L) for j in range(nkv)}
    stride = stride_of(max(kv_image_extent(im, cfg, capacity) for im in imgs.values()))
    out = {}
    for j in range(nkv):
        buf = bytearray(L * stride)
        for ly in range(L):
            data = imgs[(ly, j)].data
            buf[ly * stride:ly * stride + len(data)] = data
        out[f"kv_{j}"] = bytes(buf)
    tab = bytearray(kvtab)
    for ly in range(L):
        for j in range(nkv):
            e0 = (ly * nkv + j) * cfg.KVTAB_STRIDE
            tab[e0:e0 + 64] = kv_desc_paged(imgs[(ly, j)], cfg, ly, j, stride, tiers)
            o = e0 + 96 + 8 * cfg.HEAD_DIM
            tab[o:o + 32] = dk_kv.prompt_seed(history[ly, :, j], cfg.T)
    out["kvtab"] = bytes(tab)
    return out, L * stride


def _unit_frame():
    """The attention unit's golden module (``tmi_studies.units.spa_frame``, through the
    framework's injector bridge), imported on first use: only the sparse path needs it."""
    from agentsparse.bridge import injector

    injector.ensure(studies=True)
    from tmi_studies.units import spa_frame

    return spa_frame


HBM_PCS = 32
PC_BYTES = 1 << 28
#: the platform's limit on a kernel's HBM masters: its memory subsystem has 33 ports, port 0
#: is the platform's own, kernel masters take ports 1..32: "ERROR: [VPL-1] You have run out of
#: port connections on /hmss_0. All 33 connections are used" (v++ 2023.2, the skeleton's links
#: 2 and 3, a project note (not published), dk-skel2 a framework limitation noted by the study; a
#: master on a shared channel takes a port too)
HBM_MASTERS_MAX = 32
#: the two small buffers, each one master (sb_rd, sb_rw), and their regions in order
SBA_REGIONS = ("emb", "tokin", "gains", "kvtab")       # sb_rd: read only
SBB_REGIONS = ("rope", "stat", "dump")                  # sb_rw: rope read, stat and dump written
SB_CLIENT = {"emb": "e_rd", "tokin": "e_rd", "gains": "g_rd", "kvtab": "t_rd",
             "rope": "r_rd", "stat": "dk_seq", "dump": "d_probe"}


def _up4k(n: int) -> int:
    return -(-n // 4096) * 4096


def rope_rows(table: bytes, cfg, pos0: int, n_steps: int) -> bytes:
    """A call's ``rope`` region (contract 3.4, row = step): rows ``pos0`` to ``pos0 + n_steps -
    1`` of the packer's whole table (``pack``'s ``rope`` image, row ``p`` position ``p``),
    written at the region's offset 0, so that ``r_rd`` reads row ``step``. Refused when the
    call passes ``MAX_POS``."""
    rb = cfg.HEAD_DIM * 4
    if pos0 < 0 or n_steps < 1 or pos0 + n_steps > cfg.MAX_POS:
        raise ValueError(f"rope rows {pos0} .. {pos0 + n_steps - 1} outside 0 .. {cfg.MAX_POS - 1}")
    if len(table) != cfg.MAX_POS * rb:
        raise ValueError(f"rope table of {len(table)} bytes, not MAX_POS rows")
    return table[pos0 * rb:(pos0 + n_steps) * rb]


def small_regions(cfg, n_steps: int | None = None, probe: int = 2) -> dict[str, dict]:
    """The regions inside ``sba`` and ``sbb`` (contract 2.1, 3.4): per region its base
    (4 KiB aligned, in order), its bytes and its client. ``tokin`` holds ``N_STEPS_MAX``
    forced tokens; ``rope`` room for ``MAX_POS`` rows (``HEAD_DIM`` f32 each; a call writes its
    rows from ``pos0`` at offset 0, :func:`rope_rows`, contract 3.4); ``dump``
    ``n_steps`` records at ``probe`` (``N_STEPS_PROBED`` at level 2 when not given)."""
    L, D, HD = cfg.L, cfg.D_MODEL, cfg.HEAD_DIM
    size = {"emb": cfg.VOCAB * (32 + D), "tokin": N_STEPS_MAX * 4,
            "gains": (2 * L + 1) * D * 4, "kvtab": L * cfg.N_KV * cfg.KVTAB_STRIDE,
            "rope": cfg.MAX_POS * HD * 4, "stat": STAT_BYTES,
            "dump": rec_bytes(cfg, probe) * (N_STEPS_PROBED if n_steps is None else n_steps)}
    out = {}
    for buf, names in (("sba", SBA_REGIONS), ("sbb", SBB_REGIONS)):
        base = 0
        for n in names:
            out[n] = {"buffer": buf, "base": base, "bytes": size[n], "client": SB_CLIENT[n]}
            base = _up4k(base + size[n])
    return out


def sb_rsp_words(cfg) -> dict[str, int]:
    """Each small-buffer client's largest response in words (data beats and the status
    word, contract 3.10): the depth its response stream must hold so that a master never
    waits on a client whose own output is stalled (the order rule's deadlock: a master takes
    one request at a time, and its other two clients would wait). Reads: e_rd an embedding
    row (``(32 + D_MODEL) / 32`` beats), g_rd a gain row (``D_MODEL * 4 / 32``), t_rd a
    layer's ``N_KV`` kvtab entries, r_rd a rope row (``HEAD_DIM * 4 / 32``); writes (p_wr,
    dk_seq): the status word alone."""
    D, HD = cfg.D_MODEL, cfg.HEAD_DIM
    return {"e_rd": (32 + D) // 32 + 1, "g_rd": D * 4 // 32 + 1,
            "t_rd": cfg.N_KV * cfg.KVTAB_STRIDE // 32 + 1, "r_rd": HD * 4 // 32 + 1,
            "d_probe": 1, "dk_seq": 1}


HBM_HALF = 16           # HBM[0..15] under SLR0's left half, HBM[16..31] under its right
HBM_MAPS = ("m1", "m2")


def hbm_map(cfg, variant: str | None = None) -> dict[str, int]:
    """Every buffer of the kernel on an HBM pseudo-channel (contract 2.1 and C9 as revised
    2026-11-28: no DDR master, at most ``HBM_MASTERS_MAX`` masters, each alone on its
    channel). ``variant`` (default the configuration's ``HBM_MAP``, else ``m1``):

    - ``m1``: weight port ``w_k`` on ``HBM[k]``, ``k < P``; ``sba`` (embedding, forced tokens,
      gains, kvtab: ``sb_rd``) on ``HBM[P]``; ``sbb`` (rope, stat, dump: ``sb_rw``) on
      ``HBM[P + 1]``; K/V port ``kv_j`` on ``HBM[P + 2 + j]``. The toys, and the bitstreams
      built before 2026-11-28's rebinding.
    - ``m2`` (2026-11-28, the floorplan work; ``P >= HBM_HALF - 2``): the small buffers
      moved under the left half: ``w_k`` on ``HBM[k]`` for ``k < 14``, ``sba`` on
      ``HBM[14]``, ``sbb`` on ``HBM[15]``, ``w_k`` on ``HBM[k + 2]`` for ``k >= 14``,
      ``kv_j`` on ``HBM[P + 2 + j]`` as in ``m1``. Only the binding changes: a weight lane's
      rows are its port index's (3.6), whatever its channel.

    One master a buffer, each bound to one channel and no two on one channel."""
    P, K = cfg.P, cfg.N_KV
    v = variant or cfg.p.get("HBM_MAP", "m1")
    if v not in HBM_MAPS:
        raise ValueError(f"hbm_map: variant {v!r} is not one of {HBM_MAPS}")
    if v == "m1":
        m = {f"w_{k}": k for k in range(P)}
        m["sba"] = P
        m["sbb"] = P + 1
    else:
        left = HBM_HALF - 2
        if P < left:
            raise ValueError(f"{cfg.name}: map m2 needs P >= {left}, not {P}")
        m = {f"w_{k}": (k if k < left else k + 2) for k in range(P)}
        m["sba"], m["sbb"] = left, left + 1
    m.update({f"kv_{j}": P + 2 + j for j in range(K)})
    if len(m) > HBM_MASTERS_MAX:
        raise ValueError(f"{cfg.name}: {len(m)} HBM masters, the platform takes "
                         f"{HBM_MASTERS_MAX}")
    if max(m.values()) >= HBM_PCS:
        raise ValueError(f"{cfg.name}: needs more than {HBM_PCS} pseudo-channels")
    if len(set(m.values())) != len(m):
        raise ValueError(f"{cfg.name}: two buffers on one channel")
    return m


def link_lines(cfg, cu: str = "dk_top_1", variant: str | None = None) -> list[str]:
    """The ``[connectivity]`` lines of :func:`hbm_map` (``sp=<cu>.<buffer>:HBM[n]``)."""
    return [f"sp={cu}.{name}:HBM[{pc}]" for name, pc in hbm_map(cfg, variant).items()]


N_STEPS_MAX, N_STEPS_PROBED = 65535, 512
STAT_BYTES = 4096


def rec_bytes(cfg, probe: int) -> int:
    """``REC_BYTES(probe)`` (contract 3.8): a step's dump record. Level 0 the 32-byte word 0;
    level 1 adds every block input (``L + 1`` rows of ``D_MODEL`` f32); level 2 adds per layer
    the attn_in, o_in, mlp_in and down_in taps (a 32-byte header word and their u8 codes)
    and the q codes, and the head_in tap. 32, 139,296, 405,568 at ``l1b``."""
    L, D, HD = cfg.L, cfg.D_MODEL, cfg.HEAD_DIM
    b = 32
    if probe >= 1:
        b += (L + 1) * D * 4
    if probe >= 2:
        layer = (32 + D) + cfg.N_KV * cfg.G_Q * HD + (32 + cfg.N_HEADS * HD) + (32 + D) \
            + (32 + cfg.D_FF)
        b += L * layer + 32 + D
    return b


def dump_geometry(cfg) -> dict:
    """What bounds the dump at this point (``hbm_map``, ``small_regions``): ``rec_bytes``
    per probe level, the bytes of ``sbb``'s pseudo-channel left for the dump after the rope
    table and the status block, and whether a K/V port shares that channel (then
    ``kv_bytes``, the port's image bytes, comes off too)."""
    m = hbm_map(cfg)
    shares_kv = any(m[f"kv_{j}"] == m["sbb"] for j in range(cfg.N_KV))
    reg = small_regions(cfg, n_steps=0)
    room = PC_BYTES - reg["dump"]["base"]           # sbb's rope and stat come first
    return {"rec_bytes": tuple(rec_bytes(cfg, p) for p in (0, 1, 2)), "dump_room": room,
            "dump_shares_kv": shares_kv}


def probed_steps_max(geom: dict, probe: int, kv_bytes: int) -> int:
    """The most steps a call may run at ``probe`` (contract 2.1, ``n_steps``): ``N_STEPS_MAX``
    at level 0, else ``N_STEPS_PROBED``; and never more records than the dump's room holds
    (its pseudo-channel less the rope table and the status block and, when it shares a K/V
    port's channel, that port's ``kv_bytes``)."""
    cap = N_STEPS_MAX if probe == 0 else N_STEPS_PROBED
    room = geom["dump_room"] - (kv_bytes if geom["dump_shares_kv"] else 0)
    return max(0, min(cap, room // geom["rec_bytes"][probe]))


def pack(t: dict, cfg) -> tuple[dict[str, bytes], dict]:
    """``(images, index)``: the images by name and, per ``(matrix, layer, row)``, the
    ``(port, byte offset)`` of the row's header (for planting layout defects)."""
    for name in ("gain", "rope", "s_k", "inv_s_k", "sigma", "inv_sigma", "sig_table"):
        _no_subnormal(name, t[name])
    P = cfg.P
    ports = [bytearray() for _ in range(P)]
    index: dict = {}
    for ly in range(cfg.L):
        for name, rows, d_in, _ in cfg.matrices():
            w, m, e = t[f"w_{name}{ly}"], t[f"m_{name}{ly}"], t[f"e_{name}{ly}"]
            for r in range(cfg.padded(rows)):
                k = r % P
                index[(name, ly, r)] = (k, len(ports[k]))
                if r < rows:
                    ports[k] += block_row(cfg, name, ly, r, w, m, e)
                else:
                    ports[k] += header(r, 0, C.MATRIX[name], ly, d_in=d_in, pad=True) + \
                        mantissa_words(np.zeros(d_in // cfg.GROUP, np.uint16), cfg) + \
                        bytes(d_in // 2)
    for r in range(cfg.padded(cfg.VOCAB)):
        k = r % P
        index[("head", cfg.L, r)] = (k, len(ports[k]))
        ports[k] += head_row(cfg, r, t["w_head_hi"], t["w_head_lo"], t["m_head"],
                             t["e_head"], r >= cfg.VOCAB)
    images = {f"w_port{k}": bytes(p) for k, p in enumerate(ports)}
    emb = bytearray()
    for tok in range(cfg.VOCAB):
        emb += _word(int(t["m_emb"][tok]) | ((int(t["e_emb"][tok]) & 0xFF) << 16))
        emb += t["emb"][tok].astype(np.int8).tobytes()
    images["emb"] = bytes(emb)
    images["rope"] = t["rope"].astype("<f4").tobytes()
    images["gains"] = t["gain"].astype("<f4").tobytes()
    kv = bytearray()
    HD = cfg.HEAD_DIM
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            ent = bytearray(cfg.KVTAB_STRIDE)
            ent[64:68] = np.float32(t["sigma"][ly, j]).astype("<f4").tobytes()
            ent[68:72] = np.float32(t["inv_sigma"][ly, j]).astype("<f4").tobytes()
            ent[96:96 + 4 * HD] = t["s_k"][ly, j].astype("<f4").tobytes()
            ent[96 + 4 * HD:96 + 8 * HD] = t["inv_s_k"][ly, j].astype("<f4").tobytes()
            kv += ent
    images["kvtab"] = bytes(kv)
    if "hq_f" in t and len(t["hq_f"]):                # HADQ: the per-layer F (the host's
        images["hq_f"] = np.asarray(t["hq_f"], dtype=np.int8).tobytes()   # hq_f scalars)
    images["sig_rom"] = t["sig_table"].astype("<f4").tobytes()
    return images, index


def swap_lanes(images: dict[str, bytes], index: dict, cfg, matrix: str, layer: int,
               row: int, a: int, b: int) -> dict[str, bytes]:
    """A copy of ``images`` with the code nibbles of columns ``a`` and ``b`` of one block
    row swapped in its port's bytes (a lane mapping error in the stream)."""
    port, off = index[(matrix, layer, row)]
    d_in = dict((n, d) for n, _, d, _ in cfg.matrices())[matrix]
    code0 = off + WORD + -(-(d_in // cfg.GROUP) * cfg.M_W // cfg.BEAT_W) * WORD
    buf = bytearray(images[f"w_port{port}"])

    def get(c: int) -> int:
        byte = buf[code0 + c // 2]
        return (byte >> 4) if c & 1 else (byte & 0xF)

    def put(c: int, v: int) -> None:
        i = code0 + c // 2
        buf[i] = (buf[i] & 0x0F) | (v << 4) if c & 1 else (buf[i] & 0xF0) | v

    va, vb = get(a), get(b)
    put(a, vb)
    put(b, va)
    out = dict(images)
    out[f"w_port{port}"] = bytes(buf)
    return out


__all__ = ["hq_f_scalars", "hq_quant_arg0", "rope_rows", "DESC_FIELDS", "kv_desc", "kv_img_stride", "kv_ports", "MAGIC_ROW", "MAGIC_XQ", "WORD", "header", "pack", "pack_kv", "swap_lanes",
           "xq_words"]


def hq_f_scalars(hq_f) -> list[int]:
    """The kernel's scalars ``hq_f0`` .. ``hq_f3`` (contract 2.1, HADQ): byte ``l mod 4`` of
    word ``l div 4`` is layer ``l``'s ``F`` (two's complement), the rest 0; ``L <= 16``.
    ``dk_seq`` puts layer ``l``'s byte into its site-3 QUANT command, ``arg0 = 3 | F << 8``."""
    f = [int(v) for v in hq_f]
    if len(f) > 16 or any(not -128 <= v <= 127 for v in f):
        raise ValueError(f"hq_f: {len(f)} layers or a value outside a signed byte")
    words = [0, 0, 0, 0]
    for ly, v in enumerate(f):
        words[ly // 4] |= (v & 0xFF) << (8 * (ly % 4))
    return words


def hq_quant_arg0(f: int) -> int:
    """The site-3 QUANT command's ``arg0`` under HADQ: ``3 | (F & 0xFF) << 8``."""
    return 3 | (int(f) & 0xFF) << 8
