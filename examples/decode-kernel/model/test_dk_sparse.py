"""The sparse long-context path at kernel level (the kernel study's question log, N10, contract 3.5 "Sparse calls").

The packer's prompt image (``dk_pack.kv_image``: positional pages of ``T`` tokens behind
the sink, mean-key centroids, boundary ``64 floor((N - 1) / 64)``), its descriptor
templates (``kv_desc_paged``, the call's tiers) and port buffers (``pack_kv_paged``), and
the reference ``DkEmulatorUnit`` in sparse mode, against the attention unit's own
builders and golden (``spa_frame.write_kv_image``, ``attend_frame``). The pattern is
`dk-attn` ``tb/attn_k/test_attn_k.py::paged_frames``; here the frames are built the
way the kernel builds them: kvtab's template, the step's ``n_tail``, ``kappa_q``, ``kf``,
``g``, and the port buffer the kernel's appender wrote. Needs the injector's studies
(skipped otherwise, with the reason)."""

from __future__ import annotations

import dataclasses
import struct

import numpy as np
import pytest

import dk_config as C
import dk_fp as F
import dk_kv as K
import dk_pack
import dk_run as R

CFG = C.get("toy-D")
T, D, L, NKV, G = CFG.T, CFG.HEAD_DIM, CFG.L, CFG.N_KV, CFG.G_Q
BASES = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")


def _unit():
    try:
        from agentsparse.bridge import injector

        injector.ensure(studies=True)
        from tmi_studies.units import spa_frame
    except Exception as exc:                      # the CI venv has no injector
        pytest.skip(f"the attention unit's code is not importable here ({exc})")
    return spa_frame


def _words(rng, n: int) -> np.ndarray:
    return np.concatenate([rng.integers(1, 65536, (n, 1)), rng.integers(-127, 128, (n, D)),
                           rng.integers(-127, 128, (n, D))], axis=1)


def _hist(words_lj: np.ndarray, n: int) -> dict:
    """The emulator's history dict of one layer from ``[n, N_KV, 1 + 2 D]`` words."""
    w = words_lj[:n]
    return {"sv_new": w[:, :, 0], "k_new": w[:, :, 1:1 + D], "v_new": w[:, :, 1 + D:]}


def _emu(sparse=None, manifest="system_toyD_sparse.toml"):
    return R.emulator(R.manifest(manifest), **({"sparse": sparse} if sparse else {}))


def test_boundary_rule():
    """64 floor((N - 1) / 64): fixed at prefill; a prompt of 64 tokens or fewer has no
    page behind the sink and is refused."""
    assert [dk_pack.sparse_boundary(n) for n in (65, 128, 129, 1000, 1610, 1664)] == [
        64, 64, 128, 960, 1600, 1600]
    for n in (1, 64):
        with pytest.raises(ValueError, match="more than 64"):
            dk_pack.sparse_boundary(n)


def test_centroid_rule_rounds_half_to_even():
    """Page means under one scale for the image (absmax / 127), half to even: a mean of
    63.5 is 64 and 62.5 is 62 (half up would give 63), with the scale 1 set by page 0's
    127."""
    k = np.zeros((32, D), dtype=np.int64)
    k[:16, 0] = 127
    k[16:24, 0], k[24:, 0] = 63, 64
    k[16:24, 1], k[24:, 1] = 62, 63
    c = dk_pack.page_centroids(k, np.arange(32).reshape(2, 16))
    assert c[0, 0] == 127 and c[1, 0] == 64 and c[1, 1] == 62 and not c[:, 2:].any()


def test_centroid_rule_is_the_injectors():
    """Equal to the injector's ``centroid_int8`` with unit key scales (it imports torch;
    skipped without it)."""
    _unit()
    try:
        from tmi_studies.units.scaled_page import centroid_int8
    except Exception as exc:
        pytest.skip(f"scaled_page is not importable here ({exc})")
    for seed in range(20):
        rng = np.random.default_rng(seed)
        p = int(rng.integers(2, 40))
        q = 37 if seed % 2 else 1                 # coarse keys: many equal means
        k = rng.integers(-127, 128, (16 * p, D)) // q * q
        pages = np.arange(16 * p).reshape(-1, 16)
        want, _ = centroid_int8(k[pages].astype(np.float64).mean(1), np.ones(D))
        assert np.array_equal(dk_pack.page_centroids(k, pages), want)


def test_paged_templates_are_the_units_descriptor():
    """kvtab bytes 0..63 of a sparse call: the unit's ``KVImage.descriptor`` of the first
    decode row on the prompt image, packed by ``pack_frame``, every base plus ``base(l)``
    with the port tag; ``tail_base = base(POS) + 2,080``; the stride a multiple of 4 KiB,
    not of 16 KiB, from the whole image with the call's capacity."""
    sf = _unit()
    rng = np.random.default_rng(7)
    n, cap = 300, 340
    tiers = ((8, 8, 3), (4, 4, 5))
    hist = np.stack([np.stack([_words(rng, n) for _ in range(NKV)], 1) for _ in range(L)])
    ports, kv_bytes = dk_pack.pack_kv_paged(hist, CFG, cap, tiers,
                                            bytes(L * NKV * CFG.KVTAB_STRIDE))
    tab = ports["kvtab"]
    stride = kv_bytes // L
    assert stride % 4096 == 0 and stride % 16384 and all(
        len(ports[f"kv_{j}"]) == kv_bytes for j in range(NKV))
    for ly in range(L):
        for j in range(NKV):
            img = dk_pack.kv_image(hist[ly, :, j], CFG)
            assert img.boundary == 256 and img.n_pages == 16 and img.sink
            assert img.tail_base == img.base("POS") + 2080
            assert stride >= dk_pack.kv_image_extent(img, CFG, cap)
            assert ports[f"kv_{j}"][ly * stride:ly * stride + len(img.data)] == img.data
            d = img.descriptor(n - 1, tiers, 0, 0, G)
            d = dataclasses.replace(d, n_tail=d.n_tail + 1, **{
                b: (getattr(d, b) + ly * stride) | j << 28 for b in BASES})
            e0 = (ly * NKV + j) * CFG.KVTAB_STRIDE
            assert tab[e0:e0 + 64] == sf.pack_frame(d, np.zeros((G, D), np.int64))[:64]
            assert d.page_first == 1 and d.n_cand == 15 and d.n_tail == n + 1 - 256
            o = e0 + 96 + 8 * D
            assert tab[o:o + 32] == K.prompt_seed(hist[ly, :, j], T)


def test_kernel_frames_equal_attend_frame():
    """The kernel's sparse frames (template + step fields, on the port buffer its appender
    wrote) equal the unit's ``attend_frame`` on ``write_kv_image`` of the whole history
    (same pages and centroids), and the reference ``DkEmulatorUnit`` gives the same: 20
    decode steps after a prompt of 300 tokens (boundary 256, 15 candidates, 8 read in two
    tiers), the tail crossing a page at step 4."""
    sf = _unit()
    rng = np.random.default_rng(23)
    n, steps = 300, 20
    tiers = ((8, 8, 3), (4, 4, 5))
    words = np.stack([np.stack([_words(rng, n + steps) for _ in range(NKV)], 1)
                      for _ in range(L)])                       # [L, n + steps, N_KV, w]
    ports, kv_bytes = dk_pack.pack_kv_paged(words[:, :n], CFG, n + steps, tiers,
                                            bytes(L * NKV * CFG.KVTAB_STRIDE))
    bufs = {j: bytearray(ports[f"kv_{j}"]) for j in range(NKV)}
    tab = ports["kvtab"]
    emu = _emu({"n_prompt": n, "tiers": tiers, "capacity": n + steps})
    held = {}
    skipped = 0
    for s in range(steps):
        for ly in range(L):
            emu._layer = ly
            qc = rng.integers(-127, 128, (NKV, G, D))
            kappa = np.array([0.0011, 0.0023], dtype=np.float32)
            got = emu.attend(qc, kappa, _hist(words[ly], n + s + 1))
            for j in range(NKV):
                e0 = (ly * NKV + j) * CFG.KVTAB_STRIDE
                tpl = bytearray(tab[e0:e0 + 64])
                n_tail = struct.unpack_from("<H", tpl, 28)[0] + s
                tb = struct.unpack_from("<I", tpl, 20)[0] & ((1 << 28) - 1)
                t = n_tail - 1                                   # kv_app: the step's token
                if s == 0:
                    held[(ly, j)] = tab[e0 + 96 + 8 * D:e0 + 128 + 8 * D]
                h = held[(ly, j)] if t % T else None
                bursts = K.append_bursts(tb, t, words[ly, n + s, j], T, D, held=h)
                held[(ly, j)] = bursts[0][1]
                K.write(bufs[j], bursts)
                kq, kf = F.kappa_fixed(kappa[j])
                struct.pack_into("<H", tpl, 28, n_tail)
                struct.pack_into("<HbB", tpl, 30, kq, kf, G)
                desc, q = sf.parse_frame(bytes(tpl) + qc[j].astype(np.int8).tobytes(), D)
                desc = dataclasses.replace(desc, **{b: getattr(desc, b) & ((1 << 28) - 1)
                                                    for b in BASES})
                r = sf.attend_frame(desc, q, bytes(bufs[j]), sf.FrameParams(t=T, d=D))
                whole = dk_pack.kv_image(words[ly, :n, j], CFG)  # pages and centroids
                full = sf.write_kv_image(
                    words[ly, :n + s + 1, j, 1:1 + D], words[ly, :n + s + 1, j, 1 + D:],
                    words[ly, :n + s + 1, j, 0], whole.pages,
                    dk_pack.page_centroids(words[ly, :n, j, 1:1 + D], whole.pages),
                    boundary=whole.boundary, sink=True, params=sf.FrameParams(t=T, d=D))
                want = sf.attend_frame(full.descriptor(n + s, tiers, kq, kf, G), q, full)
                stride = kv_bytes // L
                assert bytes(bufs[j][ly * stride:ly * stride + len(full.data)]) == full.data
                assert np.array_equal(r.acc, want.acc) and np.array_equal(r.den, want.den)
                assert np.array_equal(got[0][j], r.acc) and np.array_equal(got[1][j], r.den)
                assert r.ranked and len(r.selected) == 8
                skipped += desc.n_cand - len(r.selected)
    assert skipped == steps * L * NKV * 7


def test_sparse_against_the_dense_reference():
    """Where sparse must equal the dense unit reference (``DkEmulatorUnit``, tail-only
    image): every candidate read at 8 bits (one tier covering them, unranked), bit for
    bit, because a selected page at 8 bits returns its keys exactly (``level_value``) and
    the value bytes exactly, and the blocks are the same 16-token pages in the same order
    (sink, pages ascending, tail from a boundary that is a multiple of 16). A frame with
    the dense flag on the paged image is equal too. Where it must not: a 4-bit tier over
    every page (keys and values truncated), and a ranked budget that skips pages."""
    _unit()
    rng = np.random.default_rng(5)
    n, steps = 300, 3
    w = np.stack([_words(rng, n + steps) for _ in range(NKV)], 1)
    dense = _emu(manifest="system_toyD_unit.toml")
    full = _emu({"n_prompt": n, "tiers": ((8, 8, 4096),)})
    ranked8 = _emu({"n_prompt": n, "tiers": ((8, 8, 3), (8, 8, 4096))})
    u4 = _emu({"n_prompt": n, "tiers": ((4, 4, 4096),)})
    budget = _emu({"n_prompt": n, "tiers": ((8, 8, 3), (4, 4, 5))})
    for s in range(steps):
        h = _hist(w, n + s + 1)
        qc = rng.integers(-127, 128, (NKV, G, D))
        kappa = np.array([0.0017, 0.0009], dtype=np.float32)
        ref = dense.attend(qc, kappa, h)

        def same(e, ref=ref, qc=qc, kappa=kappa, h=h):
            a = e.attend(qc, kappa, h)
            return np.array_equal(a[0], ref[0]) and np.array_equal(a[1], ref[1])

        assert same(full) and same(ranked8)
        assert not same(u4) and not same(budget)


def test_prefill_rows_are_the_dense_rows():
    """A history of at most ``n_prompt`` tokens is a prompt row: the dense unit row."""
    _unit()
    rng = np.random.default_rng(9)
    w = np.stack([_words(rng, 200) for _ in range(NKV)], 1)
    sp, dn = _emu({"n_prompt": 200, "tiers": ((8, 8, 2),)}), _emu(
        manifest="system_toyD_unit.toml")
    qc = rng.integers(-127, 128, (NKV, G, D))
    kappa = np.array([0.002, 0.001], dtype=np.float32)
    for n in (1, 77, 200):
        a, b = sp.attend(qc, kappa, _hist(w, n)), dn.attend(qc, kappa, _hist(w, n))
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_kept_image_follows_the_history():
    """The emulator keeps the prompt image and appends; a history that is not an extension
    of the last one (a control dropping an append, a teacher-forced history) starts again
    from the prompt image: the answers equal a fresh emulator's at every call."""
    _unit()
    rng = np.random.default_rng(13)
    n = 150
    w = np.stack([_words(rng, n + 6) for _ in range(NKV)], 1)
    alt = w.copy()
    alt[n + 1:, :, 1:] = rng.integers(-127, 128, alt[n + 1:, :, 1:].shape)
    sp = {"n_prompt": n, "tiers": ((8, 8, 2), (2, 2, 3))}
    kept = _emu(sp)
    qc = rng.integers(-127, 128, (NKV, G, D))
    kappa = np.array([0.003, 0.0015], dtype=np.float32)
    for src, m in ((w, 3), (w, 5), (alt, 4), (w, 2), (w, 6), (alt[:n + 1], 1)):
        a = kept.attend(qc, kappa, _hist(src, n + m))
        b = _emu(sp).attend(qc, kappa, _hist(src, n + m))
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_sparse_domain():
    """The refusal domain on paged frames (`dk-attn` ``frame_check``): a ranked
    frame with more than N_CAND_MAX = 4,096 candidates, a candidate page past the image,
    tier bits the unit has no width for, a misaligned base; and an append past the call's
    capacity (``kv_app``'s status 5)."""
    sf = _unit()
    emu = _emu({"n_prompt": 150, "tiers": ((8, 8, 2),)})
    prm = sf.FrameParams(t=T, d=D)
    img = dk_pack.kv_image(_words(np.random.default_rng(1), 150), CFG)
    d = img.descriptor(149, ((8, 8, 2), (4, 4, 3)), 40000, 20, G)
    size = len(img.data)
    emu._domain(d, size, prm)                                  # inside: no refusal
    for bad, why in ((dict(n_cand=4097, tiers=((8, 8, 2),)), "N_CAND_MAX"),
                     (dict(n_cand=1000), "outside"),
                     (dict(tiers=((8, 8, 2), (3, 4, 3))), "bits"),
                     (dict(hdr_base=d.hdr_base + 16), "alignment")):
        with pytest.raises(ValueError, match=why):
            emu._domain(dataclasses.replace(d, **bad), size, prm)
    rng = np.random.default_rng(2)
    w = np.stack([_words(rng, 150 + 70) for _ in range(NKV)], 1)
    short = _emu({"n_prompt": 150, "tiers": ((8, 8, 2),), "capacity": 160})
    qc = rng.integers(-127, 128, (NKV, G, D))
    kappa = np.array([0.002, 0.001], dtype=np.float32)
    short.attend(qc, kappa, _hist(w, 160))
    with pytest.raises(ValueError, match="status 5"):
        short.attend(qc, kappa, _hist(w, 220))


def test_the_manifest_binds_one_call():
    """``system_toyD_sparse.toml``'s emulator is the call of 1,610 prompt tokens, boundary
    1,600, budget B70, room for 64 decode tokens."""
    emu = _emu()
    assert type(emu).__name__ == "DkEmulatorSparse"
    assert emu.sparse == {"n_prompt": 1610, "boundary": 1600,
                          "tiers": dk_pack.BUDGETS["B70"], "capacity": 1674}
    assert _emu(manifest="system_toyD_unit.toml").sparse is None


def test_a_decode_row_inside_the_prompt_is_refused():
    """the kernel study's question log, F24: a run whose prompt is shorter than the call's would have its first
    decode rows read as dense prompt rows, silently. A layer call (as the framework makes
    one, with its position) below ``n_prompt`` outside the emulator's own prefill raises;
    the prefill's rows and a direct ``attend`` (tests) do not."""
    _unit()
    rng = np.random.default_rng(17)
    w = np.stack([_words(rng, 200) for _ in range(NKV)], 1)
    emu = _emu({"n_prompt": 150, "tiers": ((8, 8, 2),)})
    qc = rng.integers(-127, 128, (NKV, G, D))
    kappa = np.array([0.002, 0.001], dtype=np.float32)
    emu._pos = 120
    with pytest.raises(ValueError, match="inside this sparse call's prompt"):
        emu.attend(qc, kappa, _hist(w, 121))
    emu._prefilling = True
    emu.attend(qc, kappa, _hist(w, 121))
    emu._prefilling, emu._pos = False, 150
    emu.attend(qc, kappa, _hist(w, 151))
    emu._pos = None
    emu.attend(qc, kappa, _hist(w, 121))


def test_check_call_reads_the_runs_declared_call(tmp_path):
    """``DkEmulatorSparse.check_call``: the run directory's ``call.json`` and prompt
    position must be the emulator's call (the kernel study's question log, F24)."""
    import json

    from agentsparse.bridge.system import rundir

    emu = _emu()
    sp = emu.sparse
    call = {"n_prompt": sp["n_prompt"], "boundary": sp["boundary"],
            "tiers": [list(t) for t in sp["tiers"]], "capacity": sp["capacity"]}
    run = tmp_path / "emu"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"prompt_state": {"file": "prompt_state.npz"}}))
    rundir.write_prompt_state(run / "prompt_state.npz", {
        "position": np.int64(sp["n_prompt"]), "token": np.int64(0), "history": np.zeros(1)})
    with pytest.raises(ValueError, match="no call.json"):
        emu.check_call(run)
    (run / "call.json").write_text(json.dumps(call))
    assert emu.check_call(run)["n_prompt"] == 1610
    for k, v in (("n_prompt", 1200), ("tiers", [[8, 8, 32], [4, 4, 108]])):
        (run / "call.json").write_text(json.dumps({**call, k: v}))
        with pytest.raises(ValueError, match=k):
            emu.check_call(run)
    (run / "call.json").write_text(json.dumps(call))
    rundir.write_prompt_state(run / "prompt_state.npz", {
        "position": np.int64(1200), "token": np.int64(0), "history": np.zeros(1)})
    with pytest.raises(ValueError, match="position 1200"):
        emu.check_call(run)


def test_boundary_may_be_given():
    """A call may name its boundary (a multiple of 64, at most the prompt): the earlier 1B
    protocol's split decodes from the last prompt token, with the boundary of the whole
    prompt (``64 floor((N - 1) / 64)`` of ``N``, not of ``N - 1``)."""
    assert _emu({"n_prompt": 1024, "tiers": ((8, 8, 2),), "boundary": 1024}).sparse[
        "boundary"] == 1024
    assert _emu({"n_prompt": 1024, "tiers": ((8, 8, 2),)}).sparse["boundary"] == 960
    for b in (1000, 1088, 0):
        with pytest.raises(ValueError, match="boundary"):
            _emu({"n_prompt": 1024, "tiers": ((8, 8, 2),), "boundary": b})
