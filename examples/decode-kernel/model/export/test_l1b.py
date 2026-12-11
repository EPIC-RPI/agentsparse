"""This study's checks that need no weights (environment ``agentsparse``; ``pytest model``)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dk_export as X  # noqa: E402
import dk_l1b as K  # noqa: E402
import dk_config as C  # noqa: E402
import dk_emu as E  # noqa: E402


def test_had_equals_kernel():
    """dk_l1b.had_f32 (recipe.md D1) equals the kernel's dk_emu.had (A2) bit for bit."""
    x = np.random.default_rng(1).standard_normal((3, 8192)).astype(np.float32) * 3
    assert np.array_equal(K.had_f32(x).view(np.uint32), E.had(x).view(np.uint32))
    assert K.HAD_INV == E.had_inv(8192)


def test_rope_table_equals_kernel():
    """The export's former rotary table (scaled_freqs) equals the kernel's, first 4,096
    positions (the full table is checked by the tensors' digest)."""
    cfg = C.get("l1b")
    mine = X.rope_table(cfg, 4096)
    kern = E.rope_table(cfg)[:4096]
    assert np.array_equal(mine.view(np.uint32), kern.view(np.uint32))


def test_rope_perm_is_inverse_of_spinquant_unpermute():
    """Kernel row a*32+i of a head is Meta's row 2i+a, i.e. HF's rotate-half row order."""
    perm = X.rope_perm(64)
    meta = np.arange(64)          # Meta row index
    assert [int(meta[perm[a * 32 + i]]) for a in (0, 1) for i in (0, 5)] == [0, 10, 1, 11]


def test_fast_sparse_equals_the_emulator_at_toy_d():
    """dk_fast_sparse (the GPU carrier of a sparse call, here on the CPU) equals the
    kernel's DkEmulatorUnit(sparse=...) bit for bit at toy-D: a 130-token prompt (boundary
    128, 7 candidate pages), a ranked two-tier budget, 4 decode steps; and a budget one page
    short differs (the comparison bites)."""
    import check_fast_sparse as CS
    import dk_fast_sparse as FS

    try:
        FS.unit_torch()
    except Exception as exc:  # pragma: no cover - the injector absent
        import pytest

        pytest.skip(f"the injector's studies are not importable ({exc})")
    cfg = C.get("toy-D")
    m = CS.kernel_manifest("system_toyD_sparse.toml")
    t = E.make_tensors(cfg)
    toks = [int(x) for x in np.random.default_rng([5, 0x5052]).integers(0, cfg.VOCAB, 130)]
    sp = {"n_prompt": 130, "tiers": ((8, 8, 2), (4, 4, 3)), "capacity": 134}
    st, rec = CS.numpy_decode(E.DkEmulatorUnit(m, sparse=sp), toks, 4)
    good = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=130, tiers=sp["tiers"],
                      capacity=134)
    assert CS.compare(good, toks, st, rec)["ok"]
    bad = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=130, tiers=((8, 8, 2), (4, 4, 2)),
                     capacity=134)
    assert not CS.compare(bad, toks, st, rec)["ok"]


def test_fork_equals_a_fresh_decoder():
    """``Decoder.fork``: one prefill, then another budget (or the dense call) decodes the
    same tokens bit for bit as a decoder built for that budget from the start."""
    import check_fast_sparse as CS
    import dk_fast_sparse as FS

    try:
        FS.unit_torch()
    except Exception as exc:  # pragma: no cover - the injector absent
        import pytest

        pytest.skip(f"the injector's studies are not importable ({exc})")
    cfg = C.get("toy-D")
    t = E.make_tensors(cfg)
    toks = [int(x) for x in np.random.default_rng([6, 0x5052]).integers(0, cfg.VOCAB, 140)]
    base = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=139, tiers=((8, 8, 2),),
                      capacity=146, boundary=128)
    base.prefill(toks[:-1])
    for tiers, dense in ((((8, 8, 1), (4, 4, 2)), False), (((8, 8, 4096),), True)):
        fresh = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=139, tiers=tiers,
                           capacity=146, boundary=128, dense=dense)
        fresh.prefill(toks[:-1])
        f = base.fork(tiers=tiers, dense=dense)
        tok_a = tok_b = toks[-1]
        for _ in range(5):
            a, b = f.step(tok_a), fresh.step(tok_b)
            assert np.array_equal(a["logits"].view(np.uint32), b["logits"].view(np.uint32))
            tok_a, tok_b = FS.pick(a["logits"]), FS.pick(b["logits"])


def test_step_rows_equals_one_decoder_at_a_time():
    """``step_rows``: forks of one prefill decoded together (their row-wise ops batched)
    give each fork's logits bit for bit as stepping each alone."""
    import check_fast_sparse as CS
    import dk_fast_sparse as FS

    try:
        FS.unit_torch()
    except Exception as exc:  # pragma: no cover - the injector absent
        import pytest

        pytest.skip(f"the injector's studies are not importable ({exc})")
    cfg = C.get("toy-D")
    t = E.make_tensors(cfg)
    toks = [int(x) for x in np.random.default_rng([7, 0x5052]).integers(0, cfg.VOCAB, 140)]
    arms = ((((8, 8, 1), (4, 4, 2)), False), (((8, 8, 3),), False), (((8, 8, 4096),), True))
    base = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=139, tiers=((8, 8, 2),),
                      capacity=146, boundary=128)
    base.prefill(toks[:-1])
    many = [base.fork(tiers=ti, dense=de) for ti, de in arms]
    one = [base.fork(tiers=ti, dense=de) for ti, de in arms]
    ta = [toks[-1]] * 3
    tb = list(ta)
    for _ in range(5):
        la = FS.step_rows(many, ta)
        lb = [d.step(x)["logits"] for d, x in zip(one, tb)]
        for x, y in zip(la, lb):
            assert np.array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))
        ta = [FS.pick(x) for x in la]
        tb = [FS.pick(y) for y in lb]


def test_tail_only_decoder_is_the_dense_unit_reference():
    """``Decoder(tail_only=True)`` (a dense call on the tail-only image) equals the kernel's
    ``DkEmulatorUnit`` without a sparse call bit for bit, at a prompt too short for pages."""
    import check_fast_sparse as CS
    import dk_fast_sparse as FS

    try:
        FS.unit_torch()
    except Exception as exc:  # pragma: no cover - the injector absent
        import pytest

        pytest.skip(f"the injector's studies are not importable ({exc})")
    cfg = C.get("toy-D")
    t = E.make_tensors(cfg)
    toks = [int(x) for x in np.random.default_rng([8, 0x5052]).integers(0, cfg.VOCAB, 16)]
    m = CS.kernel_manifest("system_toyD_sparse.toml")
    st, rec = CS.numpy_decode(E.DkEmulatorUnit(m), toks, 6)
    dec = FS.Decoder(CS.fast_for(cfg, t, "cpu"), n_prompt=16, tiers=((8, 8, 1),), capacity=24,
                     tail_only=True)
    assert CS.compare(dec, toks, st, rec)["ok"]
