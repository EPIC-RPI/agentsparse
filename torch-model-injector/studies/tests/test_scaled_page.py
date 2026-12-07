"""scaled_page_attention and units.scaled_page: slices, padding, tiers, integer softmax."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tmi_studies.scaled_page import ScaledPageAttention
from tmi_studies.units import scaled_page as sp

from torch_model_injector.attention import eager_attention
from torch_model_injector.policies import get_policy

L = 200
MOD = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=2)
X = np.arange(-127, 128)


# --------------------------------------------------------------------------- golden
@pytest.mark.parametrize("repr_", sp.REPRS)
@pytest.mark.parametrize("bits", sp.BITS)
@pytest.mark.parametrize("pad", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("zf", [False, True])
def test_reconstruct_from_slices_is_truncate(repr_, bits, pad, zf) -> None:
    want = sp.truncate(X, bits, repr_, pad, zf)
    got = sp.reconstruct(sp.fragment(X, repr_), bits, repr_, pad, zf)
    assert np.array_equal(want, got)
    assert want.min() >= -128 and want.max() <= 127
    t = sp.truncate_torch(torch.tensor(X, dtype=torch.float32), bits, repr_, pad, zf)
    assert np.array_equal(t.numpy().astype(np.int64), want)


def test_truncate_by_hand() -> None:
    # two's complement, 4 bits kept: 37 = 0b0010_0101 -> 0b0010_0000 + pad 7 = 39
    assert sp.truncate([37, -37, 5, -5, 0], 4, "twos", 0.5).tolist() == [39, -41, 7, -9, 7]
    assert sp.truncate([37, -37, 5, -5, 0], 4, "twos", 0.5, True).tolist() == [39, -41, 0, 0, 0]
    # sign-magnitude: |37| = 0b010_0101 -> 0b010_0000 + 7 = 39, sign kept
    assert sp.truncate([37, -37, 5, -5, 0], 4, "signmag", 0.5).tolist() == [39, -39, 7, -7, 7]
    assert sp.truncate([37, -37, 5, 0], 4, "signmag", 0.5, True).tolist() == [39, -39, 0, 0]
    assert sp.pad_value(8, 0.5) == 0 and sp.pad_value(2, 0.5) == 31 and sp.pad_value(4, 1) == 15
    # contract section 1, amendment 2026-11-21: P1 at 4 bits, sign-magnitude, no filter
    assert sp.truncate([20, -10, 10, 5, 0], 4, "signmag", 0.5).tolist() == [23, -7, 7, 7, 7]
    assert sp.truncate([50, 60, -70, 80, 3, -4], 4, "signmag", 0.5).tolist() == [
        55, 55, -71, 87, 7, -7]
    assert sp.fragment([20, -10], "signmag")[:, 1].tolist() == [2, 0, 2, 2]


def test_page_bytes_roundtrip() -> None:
    rng = np.random.default_rng(1)
    t, d = 4, 8
    k = rng.integers(-127, 128, (t, d))
    v = rng.integers(-127, 128, (t, d))
    sv = rng.integers(1, 65536, t)
    for repr_ in sp.REPRS:
        page = sp.write_page(k, v, sv, repr_)
        assert len(page) == sp.page_bytes(t, d, 8) == 2 * t + 4 * t * d // 2
        for bits in sp.BITS:
            kr, vr, s = sp.read_page(page, t, d, bits, repr_, 0.5, True)
            assert np.array_equal(kr, sp.truncate(k, bits, repr_, 0.5, True))
            assert np.array_equal(vr, sp.truncate(v, bits, repr_, 0.5, True))
            assert np.array_equal(s, sv)
    with pytest.raises(ValueError):
        sp.read_page(page[:sp.page_bytes(t, d, 4)], t, d, 6)


def test_tiers() -> None:
    tl = sp.parse_tiers("8:2,4:3,2:1")
    assert sp.tier_of_rank(np.arange(8), tl).tolist() == [8, 8, 4, 4, 4, 2, 0, 0]
    r = torch.arange(8)
    assert sp.tier_of_rank_torch(r, tl).tolist() == [8, 8, 4, 4, 4, 2, 0, 0]
    assert sp.rank_blocks([3, 5, 5, 1], [True, True, True, False]).tolist() == [2, 0, 1, 3]
    for bad in ("4:2,8:2", "8:0", "5:2", "8:2,8:1", "x"):
        with pytest.raises(ValueError):
            sp.parse_tiers(bad)


def test_exponent_and_forms() -> None:
    rng = np.random.default_rng(2)
    s = rng.integers(-300_000, 300_000, 40)
    v = rng.integers(-127, 128, (40, 8))
    sv = rng.integers(1, 65536, 40)
    kappa = 0.0125 * 0.088 / math.log(2)  # a score scale x 1/sqrt(128) x log2(e)
    kq, kf = sp.kappa_fixed(kappa)
    assert 1 << 15 <= kq < 1 << 16 and abs(kq * 2.0 ** -kf / kappa - 1) < 2 ** -15
    acc, den = sp.attend(s, sv, v, kq, kf, form="two_pass")
    z = s * kappa
    p = np.exp2(z - z.max())
    ref = (p * sv) @ v / p.sum()
    assert np.abs(acc / den - ref).max() / np.abs(ref).max() < 0.02
    blocks = np.repeat(np.arange(5), 8)
    ao, do = sp.attend(s, sv, v, kq, kf, form="online", block_of=blocks)
    assert np.abs(ao / do - acc / den).max() / np.abs(acc / den).max() < 1e-3
    m = sp.ref_ceil(int(sp.logit2(s, kq, kf).max()))
    af, df = sp.attend(s, sv, v, kq, kf, form="fixed_ref", ref=m)
    assert np.array_equal(af, acc) and df == den  # the tight reference is two passes
    a2, d2 = sp.attend(s, sv, v, kq, kf, form="fixed_ref", ref=m + 3)  # a loose one
    assert np.abs(a2 / d2 - acc / den).max() / np.abs(acc / den).max() < 0.02
    with pytest.raises(ValueError):
        sp.attend(s, sv, v, kq, kf, form="fixed_ref", ref=m - 1)
    y = torch.tensor(sp.logit2(s, kq, kf), dtype=torch.float64)
    et = sp.exp2_neg_torch(y, torch.tensor(float(m), dtype=torch.float64))
    assert np.array_equal(et.numpy().astype(np.int64), sp.exp2_neg(sp.logit2(s, kq, kf), m))


# --------------------------------------------------------------------------- policy
@pytest.fixture(scope="module")
def qkv():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 8, L, 64, generator=g)
    k = torch.randn(1, 2, L, 64, generator=g)
    v = torch.randn(1, 2, L, 64, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def run(qkv, **cfg):
    q, k, v, mask = qkv
    p = ScaledPageAttention(**cfg)
    p.prepare(MOD)
    try:
        out, _ = p.attention(MOD, q, k, v, mask, scaling=0.125)
        return out, p.stats()
    finally:
        p.restore(MOD)


def test_registered_and_label_keeps_tiers() -> None:
    assert get_policy("scaled_page_attention") is ScaledPageAttention
    p = ScaledPageAttention(tiers="8:2,4:4", zero_filter=True)
    assert p.config["tiers"] == "8:2,4:4" and p.B == 6


def test_everything_at_8_bits_is_close_to_eager(qkv) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    out, st = run(qkv, tiers="8:64", gqa="per_head")
    assert (out - ref).abs().max() < 0.05  # int8 keys, values and query
    assert st["blocks_b4_per_fetch"] == 0 and st["meta_bytes_per_fetch"] == 0
    assert st["mean_weight_tv_vs_8bit"] == 0


@pytest.mark.parametrize("cfg", [dict(mode="page", tiers="8:2,4:2,2:2"),
                                 dict(mode="page", tiers="8:1,6:1,4:2", gqa="per_head"),
                                 dict(mode="cluster", tiers="8:2,2:4", seed=1),
                                 dict(mode="page", tiers="8:2,4:2", softmax="fixed_ref"),
                                 dict(mode="cluster", tiers="8:2,4:2", softmax="online")])
def test_teacher_forcing_is_causal(qkv, cfg) -> None:
    q, k, v, mask = qkv
    out, st = run(qkv, **cfg)
    t0 = 130
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t0 + 1:] = -k2[:, :, t0 + 1:]
    v2[:, :, t0 + 1:] = -v2[:, :, t0 + 1:]
    out2, _ = run((q, k2, v2, mask), **cfg)
    # the static scales (A1) come from the whole window; negation keeps every absmax, so
    # the future changes and the scales do not
    assert torch.equal(out[:, :t0 + 1], out2[:, :t0 + 1])
    assert st["rows_sparse"] > 0


def test_integer_forms_agree_with_numpy(qkv) -> None:
    for form in ("two_pass", "fixed_ref", "online"):
        out, st = run(qkv, tiers="8:2,4:2,2:2", softmax=form, check_rows=16)
        assert st["checked_frames"] > 0 and st["check_mismatches"] == 0
        assert st.get("ref_violations", 0) == 0
        if form == "fixed_ref":
            # the Quest bound of random 64-channel keys is loose: most weights underflow
            assert st["mean_ref_slack_log2"] > 0 and st["mean_exp_zero_frac"] > 0
            continue
        assert st["den_zero_rows"] == 0
        ref, _ = run(qkv, tiers="8:2,4:2,2:2")
        assert (out - ref).abs().max() < 0.05
        if form == "online":
            assert st["online_rel_diff_max"] < 1e-3


def test_traffic_matches_the_parent_at_8_bits_and_counts_tiers(qkv) -> None:
    _, st = run(qkv, tiers="8:3")
    assert st["k_bytes_per_fetch"] == pytest.approx(st["full8_k_bytes_per_fetch"])
    assert st["meta_bytes_per_fetch"] == pytest.approx(st["full8_meta_bytes_per_fetch"])
    _, st2 = run(qkv, tiers="8:1,4:2,2:4")
    # same bytes per selected block budget: 1 + 2/2 + 4/4 = 3 full pages on a sparse row
    assert st2["blocks_b4_per_fetch"] > 0 and st2["blocks_b2_per_fetch"] > 0
    assert st2["kv_bytes_b4_per_fetch"] == pytest.approx(
        st2["blocks_b4_per_fetch"] * 16 * 64 * 2 * 4 / 8)
    assert st2["k_bytes_per_fetch"] <= st["k_bytes_per_fetch"] + 1e-9
    assert st2["scale_bytes_per_fetch"] > st["scale_bytes_per_fetch"]  # more pages read


def test_options_are_checked() -> None:
    with pytest.raises(ValueError):
        ScaledPageAttention(mode="cluster", softmax="fixed_ref")
    with pytest.raises(ValueError):
        ScaledPageAttention(pad=1.5)
    with pytest.raises(ValueError):
        ScaledPageAttention(kv="q")


def test_record_carries_the_declared_traffic_stats() -> None:
    from torch_model_injector.eval.evaluator import record_fields

    doc = {"injector": {"spec": {"policy": "scaled_page_attention",
                                 "config": {"tiers": "8:2,4:4"}},
                        "summary": {"mean_bytes_per_token_kv_head": 1234.5,
                                    "mean_mass_captured": 0.9, "mean_unlisted": 3.0}},
           "results": {"wikitext": {"word_perplexity,none": 10.0}}, "_run_meta": {}}
    rec = record_fields(doc)
    assert rec["metrics"]["bytes_per_token_kv_head"] == {"value": 1234.5, "unit": "bytes"}
    assert rec["metrics"]["mass_captured"]["unit"] == "fraction"
    assert "unlisted" not in rec["metrics"]
    # a policy without record_stats is unchanged
    doc["injector"]["spec"] = {"policy": "block_topk_attention", "config": {}}
    assert "bytes_per_token_kv_head" not in record_fields(doc)["metrics"]


@pytest.mark.parametrize("cfg", [dict(mode="page", block=32, tiers="8:1,4:2"),
                                 dict(mode="cluster", block=32, tiers="8:1,2:2")])
def test_page_size_32(qkv, cfg) -> None:
    _, st = run(qkv, **cfg)
    assert st["rows_sparse"] > 0
    assert st["kv_bytes_b8_per_fetch"] > 0


def test_summary_sums_counts_and_maximises_worst_cases(qkv) -> None:
    from torch_model_injector.eval.evaluator import record_fields
    from torch_model_injector.metrics import summarize

    per = {}
    for layer, rel in ((0, 1e-6), (1, 5e-5)):
        per[f"l{layer}"] = {"kind": "attention", "stats": {
            "kv_bytes_dense": 1.0, "checked_frames": 4, "check_mismatches": 0,
            "online_rel_diff_max": rel}, "summable": list(ScaledPageAttention.summable_stats),
            "maxima": list(ScaledPageAttention.max_stats)}
    sm = summarize(per)
    assert sm["total_checked_frames"] == 8 and sm["max_online_rel_diff_max"] == 5e-5
    doc = {"injector": {"spec": {"policy": "scaled_page_attention", "config": {}},
                        "summary": sm}, "results": {}, "_run_meta": {}}
    m = record_fields(doc)["metrics"]
    assert m["checked_frames"]["value"] == 8 and m["online_rel_diff_max"]["value"] == 5e-5


def test_a_disagreeing_fast_path_stops_the_run(qkv, monkeypatch) -> None:
    real = sp.attend
    monkeypatch.setattr(sp, "attend", lambda *a, **k: (real(*a, **k)[0] + 1, real(*a, **k)[1]))
    with pytest.raises(RuntimeError, match="disagrees"):
        run(qkv, tiers="8:2,4:2", softmax="two_pass", check_rows=4)
    with pytest.raises(ValueError):
        sp.exp2_neg_torch(torch.tensor([600.0], dtype=torch.float64),
                          torch.tensor(2.0, dtype=torch.float64))


def test_split_regions_price_keys_and_values_apart(qkv) -> None:
    _, st = run(qkv, tiers="8:1,2:4", kv="v")
    # keys at 8 bits (2 KiB... here D 64: 1 KiB + scales) and values at 2 bits, two ranges
    assert st["requests"] > 0 and st["bytes_read"] == pytest.approx(st["bytes_per_fetch"])


def test_every_page_read_pays_its_scales_and_dense_equals_the_reference(qkv) -> None:
    _, st = run(qkv, tiers="8:4096")
    pages = sum(st[f"blocks_b{b}_per_fetch"] for b in sp.BITS)
    assert st["scale_bytes_per_fetch"] == pytest.approx(pages * 2 * 16)
    assert st["ratio_vs_shared_dense"] == pytest.approx(1.0)
    _, st2 = run(qkv, tiers="8:1,4:2,2:2")
    pages2 = sum(st2[f"blocks_b{b}_per_fetch"] for b in sp.BITS)
    assert st2["scale_bytes_per_fetch"] == pytest.approx(pages2 * 2 * 16)


# --------------------------------------------------------------------------- page levels
def test_page_levels_by_hand() -> None:
    # contract section 1 (amendment 2026-11-21): a channel with page min -90 and max 37
    # (r = 127); key 20 is stored as round(110 * 255 / 127) = round(220.87) = 221 = 0b11011101
    assert sp.level_code(20, -90, 37) == 221
    # 2 bits: L = 0b11 << 6 + 31 = 223 -> -90 + round(127 * 223 / 255) = -90 + 111 = 21
    # 4 bits: L = 0b1101 << 4 + 7 = 215 -> -90 + round(107.08) = 17; 6 bits: L = 220 + 1 =
    # 221 -> -90 + round(110.07) = 20; 8 bits: exact
    assert [int(sp.truncate_levels(20, b, -90, 37)) for b in (2, 4, 6, 8)] == [21, 17, 20, 20]
    assert sp.level_code(5, 5, 5) == 0 and sp.truncate_levels(5, 2, 5, 5) == 5
    with pytest.raises(ValueError):
        sp.level_code(40, -90, 37)


def test_page_levels_exhaustive() -> None:
    lo, hi = np.meshgrid(X, X, indexing="ij")
    keep = lo <= hi
    lo, hi = lo[keep], hi[keep]
    # every key of every (lo, hi) pair: x = lo + t for t in 0 .. hi - lo
    reps = hi - lo + 1
    lo_x, hi_x = np.repeat(lo, reps), np.repeat(hi, reps)
    x = lo_x + (np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps))
    code = sp.level_code(x, lo_x, hi_x)
    assert code.min() >= 0 and code.max() <= 255
    sl = sp.fragment(code, "twos")  # the code's slices: the high ones are its high bits
    for bits in sp.BITS:
        got = sp.truncate_levels(x, bits, lo_x, hi_x)
        assert (got >= lo_x).all() and (got <= hi_x).all()  # the page's bound still holds
        if bits == 8:
            assert np.array_equal(got, x)  # lossless at 8 bits
        hi_byte = sum(sl[j].astype(np.int64) << (6 - 2 * j) for j in range(bits // 2))
        assert np.array_equal(hi_byte, (code >> (8 - bits)) << (8 - bits))
        sub = slice(0, None, 97)  # torch on a sample of the 2.8 million triples
        xt, lt, ht = (torch.tensor(a[sub], dtype=torch.float32) for a in (x, lo_x, hi_x))
        t = sp.truncate_levels_torch(xt, bits, lt, ht)
        assert np.array_equal(t.numpy().astype(np.int64), got[sub])
    # monotone in the key within one page channel
    one = sp.truncate_levels(np.arange(-90, 38), 2, -90, 37)
    assert (np.diff(one) >= 0).all() and len(set(one.tolist())) == 4


def test_page_levels_cut_the_low_bit_key_error(qkv) -> None:
    _, code = run(qkv, mode="cluster", tiers="8:2,2:4")
    _, page = run(qkv, mode="cluster", tiers="8:2,2:4", key_levels="page")
    assert page["logit_err_rms_b2"] < code["logit_err_rms_b2"]
    assert page["key_levels"] == "page" and "key_levels" not in code
    # packed pages: the min/max (2 D) lead every selected page's range; same selection
    assert code["level_bytes_per_fetch"] == 0 and page["level_bytes_per_fetch"] > 0
    assert page["bytes_per_fetch"] == pytest.approx(code["bytes_per_fetch"]
                                                    + page["level_bytes_per_fetch"])
    assert page["requests_per_fetch"] >= code["requests_per_fetch"]


def test_page_levels_in_page_mode_cost_bytes_only_on_unranked_rows(qkv) -> None:
    # every row ranked (more candidates than the first tier's 1 page): the metadata pass
    # read every candidate's min/max already
    _, st = run(qkv, mode="page", tiers="8:1,4:4", key_levels="page")
    _, ref = run(qkv, mode="page", tiers="8:1,4:4")
    assert st["level_bytes_per_fetch"] < 0.2 * st["meta_bytes_per_fetch"]
    _, un = run(qkv, mode="page", tiers="4:4096", key_levels="page")  # never ranked
    assert un["meta_bytes_per_fetch"] == 0 and un["level_bytes_per_fetch"] > 0
    assert st["mean_weight_tv_vs_8bit"] <= ref["mean_weight_tv_vs_8bit"] + 0.01


@pytest.mark.parametrize("cfg", [dict(mode="page", tiers="8:2,2:4", key_levels="page"),
                                 dict(mode="cluster", tiers="8:2,2:4", key_levels="page",
                                      kv="k"),
                                 dict(mode="cluster", tiers="8:2,4:4", centroid="int8")])
def test_new_options_are_causal(qkv, cfg) -> None:
    test_teacher_forcing_is_causal(qkv, cfg)


def test_online_runs_in_the_loop_bit_exact(qkv) -> None:
    for mode in ("page", "cluster"):
        out, st = run(qkv, mode=mode, tiers="8:2,4:2,2:2", softmax="online", check_rows=16)
        assert st["in_loop"] == "online"
        assert st["checked_frames"] > 0 and st["check_mismatches"] == 0
        tp, st2 = run(qkv, mode=mode, tiers="8:2,4:2,2:2", softmax="two_pass", check_rows=16)
        assert (out - tp).abs().max() < 0.02
        for s in (st, st2):
            assert s["two_pass_float_err_max"] < 0.05 and s["online_float_err_max"] < 0.05


def test_centroid_int8_is_a_cluster_option(qkv) -> None:
    _, st = run(qkv, mode="cluster", tiers="8:2,4:4", centroid="int8")
    assert st["centroid"] == "int8" and st["rows_sparse"] > 0
    with pytest.raises(ValueError):
        ScaledPageAttention(mode="page", centroid="int8")
    with pytest.raises(ValueError):
        ScaledPageAttention(key_levels="tokens")


# --------------------------------------------------------------------------- tier analysis
def test_oracle_rank_captures_at_least_the_metadata_mass(qkv) -> None:
    _, meta = run(qkv, tiers="8:2,4:4")
    _, orc = run(qkv, tiers="8:2,4:4", rank="oracle")
    _, ot = run(qkv, tiers="8:2,4:4", rank="oracle_tier")
    assert orc["mass_captured"] >= meta["mass_captured"] - 1e-9
    assert orc["rank"] == "oracle" and "rank" not in meta
    # oracle_tier keeps the metadata's selection: same pages, same bytes, other tiers
    assert ot["mass_captured"] == pytest.approx(meta["mass_captured"])
    assert ot["bytes_per_fetch"] == pytest.approx(meta["bytes_per_fetch"])
    assert ot["mean_mass_b8"] >= meta["mean_mass_b8"] - 1e-9
    assert orc["bytes_per_fetch"] == pytest.approx(meta["bytes_per_fetch"])


def test_fixed_operand_bits_price_each_operand(qkv) -> None:
    _, t = run(qkv, tiers="8:2,4:6")
    _, k4 = run(qkv, tiers="8:2,4:6", key_bits=4)
    _, v2 = run(qkv, tiers="8:2,4:6", value_bits=2)
    assert k4["v_bytes_per_fetch"] == pytest.approx(t["v_bytes_per_fetch"])
    assert k4["k_bytes_per_fetch"] < t["k_bytes_per_fetch"]
    assert v2["k_bytes_per_fetch"] == pytest.approx(t["k_bytes_per_fetch"])
    assert v2["v_bytes_per_fetch"] < t["v_bytes_per_fetch"]
    # the sink and newest pages stay at 8 bits: keys of selected pages at 4 = the tiered
    # keys minus half of the 8-bit tier's key bytes
    sel8 = t["kv_bytes_b8_per_fetch"] / 2 - (k4["kv_bytes_b8_per_fetch"]
                                             - t["kv_bytes_b8_per_fetch"] / 2)
    assert sel8 > 0
    assert k4["key_bits"] == 4 and k4["logit_err_rms_b4"] > 0
    with pytest.raises(ValueError):
        ScaledPageAttention(key_bits=3)
    with pytest.raises(ValueError):
        ScaledPageAttention(key_bits=4, kv="k")
    dense = ScaledPageAttention.dense_config({"tiers": "8:2", "key_bits": 4,
                                              "probe_rows": 2}, 64)
    assert dense == {"tiers": "8:64"}


@pytest.mark.parametrize("cfg", [dict(mode="page", tiers="8:2,4:4", rank="oracle"),
                                 dict(mode="cluster", tiers="8:2,4:4", rank="oracle_tier"),
                                 dict(mode="page", tiers="8:2,4:6", key_bits=4,
                                      value_bits=2)])
def test_analysis_options_are_causal(qkv, cfg) -> None:
    test_teacher_forcing_is_causal(qkv, cfg)


def test_mass_statistics(qkv, monkeypatch) -> None:
    monkeypatch.setattr(ScaledPageAttention, "MIN_CAND", 4)
    _, st = run(qkv, tiers="8:2,4:4", mass_stats=True)
    tops = [st[f"mean_pm_top{n}"] for n in (1, 4, 8)]
    assert 0 < tops[0] <= tops[1] <= tops[2] <= 1 + 1e-9
    assert st["mean_pm_top64"] == pytest.approx(1.0)
    for n in (8,):
        assert st[f"mean_pm_cap_oracle_{n}"] >= st[f"mean_pm_cap_pred_{n}"] - 1e-9
    assert -1 <= st["mean_pm_spearman"] <= 1 and st["mean_pm_eff_pages"] >= 1
    assert 0 < st["mean_pm_cand_mass"] < 1
    assert st["mean_pm_l2r_0_3"] >= 0
    # splits of masses sorted in decreasing order: the first group is never lighter
    assert st["mean_pm_tier_gap_oracle"] >= 0 and st["mean_pm_tier_gap_sel_oracle"] >= 0
    assert st["mean_pm_top8_e"] == pytest.approx(st["mean_pm_top8"])  # layer 2: band e only
    assert "mean_pm_top8_m" not in st
    for k in ("oe_total", "oe_select", "oe_precision", "oe_keys", "oe_values"):
        assert st[f"mean_{k}"] >= 0
    _, u8 = run(qkv, tiers="8:6", mass_stats=True)
    assert u8["mean_oe_precision"] == 0 and u8["mean_oe_keys"] == 0
    _, orc = run(qkv, tiers="8:2,4:4", mass_stats=True, rank="oracle")
    assert orc["mean_pm_spearman"] == pytest.approx(1.0)
    assert orc["mean_oe_select"] <= st["mean_oe_select"] + 1e-9


def test_lagrange_allocation_by_hand() -> None:
    bits = torch.tensor((0, 2, 4, 6, 8))
    big, small = 1.0, 1e-4
    # page 0 heavy, page 1 light: noise falls 16x per 2 bits; 6 units to spend
    noise = torch.tensor((4.0, 1.0, 1 / 16, 1 / 256, 0.0), dtype=torch.float64)
    E = torch.stack([big * noise, small * noise])
    got = ScaledPageAttention._lagrange(E, 6, bits)
    assert int(got.sum()) // 2 <= 6 and got[0] > got[1]
    assert got.tolist() == [8, 4]
    assert ScaledPageAttention._lagrange(E, 0, bits).tolist() == [0, 0]


def test_probe_menu(qkv) -> None:
    _, st = run(qkv, tiers="8:6", probe_rows=2)
    assert st["pr_rows"] > 0
    # the point's own allocation is the uniform 8-bit read of its bytes, in predicted order
    assert st["mean_pr_err_own"] == pytest.approx(st["mean_pr_err_u8"])
    for a in ("u4", "u6", "t84", "u4o", "t84o", "mdl", "add"):
        assert st[f"mean_pr_err_{a}"] >= 0
    # single 8-bit pages make no error; a dropped page more than a 6-bit one
    assert st["mean_pr_noise_kv_b0"] > st["mean_pr_noise_kv_b6"]
    assert "pr_slope_kv_b4" in st and "pr_add_bits_slope" in st
    _, t = run(qkv, tiers="8:2,4:4", probe_rows=2)
    assert t["mean_pr_err_own"] == pytest.approx(t["mean_pr_err_t84"])


def test_record_carries_the_analysis_stats() -> None:
    rs = ScaledPageAttention.record_stats
    for k in ("pm_top8", "pm_top8_l", "pm_cap_pred_16_c64", "oe_select", "pr_err_add",
              "pr_slope_v_b4", "pr_add_bits_slope", "pr_rows"):
        assert k in rs


def test_dense_prefill_is_eager_and_decode_rows_are_sparse(qkv) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    p = ScaledPageAttention(tiers="8:2,4:2", prefill="dense", q_chunk=64)
    p.prepare(MOD)
    out, _ = p.attention(MOD, q, k, v, mask, scaling=0.125)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)  # same math; matmul blocking
    # one decode row (q_len 1) at the last position: sparse, as without prefill="dense"
    o1, _ = p.attention(MOD, q[:, :, -1:], k, v, None, scaling=0.125)
    p2 = ScaledPageAttention(tiers="8:2,4:2")
    p2.prepare(MOD)
    o2, _ = p2.attention(MOD, q[:, :, -1:], k, v, None, scaling=0.125)
    assert torch.equal(o1, o2) and not torch.allclose(o1, ref[:, -1:], atol=1e-4)
    assert p.stats()["prefill"] == "dense"


def test_static_scales_from_a_recording_run(qkv, tmp_path) -> None:
    rec = tmp_path / "calib"
    _, st = run(qkv, tiers="8:2,4:4", calib_record=str(rec))
    assert (rec / "layer2.pt").is_file()
    # the same data recorded and read back: the scales equal the window's own
    o_win, _ = run(qkv, tiers="8:2,4:4")
    o_cal, sc = run(qkv, tiers="8:2,4:4", calib=str(rec))
    assert torch.allclose(o_win, o_cal, atol=1e-5) and sc["mean_k_clip_frac"] == 0
    # scales from smaller data: keys beyond the range clamp and are counted
    q, k, v, mask = qkv
    small = (q, k * 0.5, v * 0.5, mask)
    run(small, tiers="8:2,4:4", calib_record=str(tmp_path / "small"))
    _, sc2 = run(qkv, tiers="8:2,4:4", calib=str(tmp_path / "small"))
    assert sc2["mean_k_clip_frac"] > 0
    with pytest.raises(FileNotFoundError):
        run(qkv, tiers="8:2", calib=str(tmp_path / "none"))
    with pytest.raises(ValueError):
        ScaledPageAttention(calib="a", calib_record="b")


def test_exact_is_the_eager_reference_on_every_call(qkv) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    out, st = run(qkv, tiers="8:2", exact=True, q_chunk=64)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5) and st["exact"] is True
    # a decode row (q_len 1) too, with or without a dense prefill
    for cfg in ({}, {"prefill": "dense"}, {"prefill": "dense", "sparse_tail": 8}):
        p = ScaledPageAttention(tiers="8:2", exact=True, calib="none", **cfg)
        p.prepare(MOD)
        o1, _ = p.attention(MOD, q[:, :, -1:], k, v, None, scaling=0.125)
        assert torch.allclose(o1, ref[:, -1:], atol=1e-6, rtol=1e-5)


def test_sparse_tail_reads_the_last_prefill_rows_sparsely(qkv) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    sparse, _ = run(qkv, tiers="8:2,4:2")
    tail = 24
    out, st = run(qkv, tiers="8:2,4:2", prefill="dense", sparse_tail=tail, q_chunk=64)
    assert st["sparse_tail"] == tail
    assert torch.allclose(out[:, :-tail], ref[:, :-tail], atol=1e-6, rtol=1e-5)
    assert torch.allclose(out[:, -tail:], sparse[:, -tail:], atol=1e-6)
    assert not torch.allclose(out[:, -tail:], ref[:, -tail:], atol=1e-4)
    # a tail as long as the call: every row sparse; the default tail 0: every row dense
    whole, _ = run(qkv, tiers="8:2,4:2", prefill="dense", sparse_tail=L)
    assert torch.allclose(whole, sparse, atol=1e-6)
    none, st0 = run(qkv, tiers="8:2,4:2", prefill="dense", q_chunk=64)
    assert torch.allclose(none, ref, atol=1e-6, rtol=1e-5) and "sparse_tail" not in st0
    with pytest.raises(ValueError):
        ScaledPageAttention(sparse_tail=4)
    with pytest.raises(ValueError):
        ScaledPageAttention(prefill="dense", sparse_tail=-1)


# --------------------------------------------------------------------------- plane ranking
def test_plane_ranking_golden_by_hand() -> None:
    assert sp.plane_bytes(16, 128) == 512 == 2 * (2 * 128)  # one plane = 2x the min/max
    assert sp.plane_bytes(16, 128, 2) == 1024
    # one plane of a sign-magnitude code: the sign and the top magnitude bit, padded
    got = sp.plane_keys([100, -100, 10], 1, "signmag", 0.5)
    assert got.tolist() == [95, -95, 31]
    assert np.array_equal(sp.plane_keys(X, 2, "twos", 0.5), sp.truncate(X, 4, "twos", 0.5))
    # page-local levels: the top plane of the code 255 is 3 -> level 223 -> 37 in [-50, 50]
    assert sp.plane_keys([50], 1, pad=0.5, lo=[-50], hi=[50]).tolist() == [37]
    with pytest.raises(ValueError):
        sp.plane_keys([1], 1, lo=[0])
    m = sp.approx_page_mass([[0.0, 0.0, math.log(2.0)]], [0, 1, 1], 2)
    assert np.allclose(m, [0.25, 0.75])
    m2 = sp.approx_page_mass([[0.0, 0.0, math.log(2.0)], [0.0, 0.0, 0.0]], [0, 1, -1], 2)
    assert np.allclose(m2, [(0.25 + 1 / 3) / 2, (0.25 + 1 / 3) / 2])
    q = sp.rank_quality([3, 2, 1, 0], [0.4, 0.3, 0.2, 0.1], 2)
    assert q == pytest.approx({"spearman": 1.0, "overlap": 1.0, "captured": 0.7,
                               "oracle": 0.7})
    q = sp.rank_quality([0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1], 2)
    assert q == pytest.approx({"spearman": -1.0, "overlap": 0.0, "captured": 0.3,
                               "oracle": 0.7})
    b, a = [5, 4, 3, 2, 1, 0], [0, 1, 2, 3, 9, 9]
    assert sp.two_stage(b, a, 2, 2).tolist() == [3, 2]
    assert sp.two_stage(b, a, 2, 3).tolist() == [4, 5]  # ties to the lower index
    assert sp.rank_bytes(100, 8, 0, 0, 16, 128, False) == 25600
    assert sp.rank_bytes(100, 8, 1, 2, 16, 128, True) == 25600 + 512 * 16
    assert sp.rank_bytes(100, 8, 1, 0, 16, 128, True) == 512 * 100 + 25600
    assert sp.rank_bytes(10, 8, 2, 4, 16, 128, False) == 2560 + 1024 * 10  # all 10 pages


def test_rank_statistics_agree_with_the_golden_functions(qkv, monkeypatch) -> None:
    monkeypatch.setattr(ScaledPageAttention, "MIN_CAND", 4)
    seen = {}
    orig = ScaledPageAttention._rank_stats

    def spy(self, r, pm, qi, lscale, causal, groups, blocks, s8, qsel):
        seen.update(r=r, pm=pm, qi=qi, lscale=lscale, causal=causal, groups=groups,
                    blocks=blocks, s8=s8, ki=self._cur["ki"], scores=self._plane_scores(
                        r, qi, lscale, causal, groups, blocks, s8),
                    cheap=self._cheap_bounds(r, qsel, groups), qsel=qsel,
                    sk=self._cur["sk"], meta=self._cur["meta_int"])
        return orig(self, r, pm, qi, lscale, causal, groups, blocks, s8, qsel)

    monkeypatch.setattr(ScaledPageAttention, "_rank_stats", spy)
    _, st = run(qkv, tiers="8:2,4:4", rank_stats=True, mass_stats=True, q_chunk=256)
    # the bound's statistics are the mass statistics' predicted ones
    assert st["mean_rq_sp_qb"] == pytest.approx(st["mean_pm_spearman"])
    assert st["mean_rq_cap8_qb"] == pytest.approx(st["mean_pm_cap_pred_8"])
    assert st["mean_rq_cap8_oracle"] == pytest.approx(st["mean_pm_cap_oracle_8"])
    for v in ("qb", "qb4", "qbc2", "p1", "p2", "p1lv", "p2lv"):
        assert -1 <= st[f"mean_rq_sp_{v}"] <= 1
        assert st[f"mean_rq_cap8_{v}"] <= st["mean_rq_cap8_oracle"] + 1e-9
    # 12 candidate pages at most: the bound's top 2 x 8 is every candidate
    assert st["mean_rq_cap8_2s2_p1lv"] == pytest.approx(st["mean_rq_cap8_p1lv"])
    # one row against units.scaled_page (the last row of KV head 1)
    r, pm, s8, b = seen["r"], seen["pm"], seen["s8"], seen["blocks"]
    g, ll, groups = 1, s8.shape[1] - 1, seen["groups"]
    cand = r["cand"][g, ll].numpy()
    pages = np.nonzero(cand)[0]
    ki = seen["ki"][g].numpy().astype(np.int64)
    blk = b.blk_of[g].numpy()
    lo = np.full_like(ki, 0)
    hi = np.full_like(ki, 0)
    for j in range(b.nbk):
        t = blk == j
        lo[t], hi[t] = ki[t].min(0), ki[t].max(0)
    heads = range(g * groups, (g + 1) * groups)
    qi = seen["qi"][list(heads), ll].numpy()
    ls = seen["lscale"][list(heads), ll].numpy()
    att = (np.isin(blk, pages) | r["dense"][ll].numpy()) & seen["causal"][ll].numpy()
    for name, planes, lv in (("p1", 1, False), ("p2lv", 2, True)):
        kh = (sp.plane_keys(ki, planes, "twos", 0.5, lo=lo, hi=hi) if lv
              else sp.plane_keys(ki, planes, "twos", 0.5))
        k_used = np.where(np.isin(blk, pages)[:, None], kh, ki)
        z = (qi @ k_used.T) * ls
        po = np.where(np.isin(blk, pages), blk, -1)
        want = sp.approx_page_mass(z[:, att], po[att], b.nbk)[pages]
        got = seen["scores"][name][g, ll].numpy()[pages]
        assert np.allclose(got, want, rtol=1e-4, atol=1e-7)
        q = sp.rank_quality(got, pm[g, ll].numpy()[pages], 4)
        assert -1 <= q["spearman"] <= 1
    # the cheaper bounds by hand for that row: 4-bit min/max rounded outward, page pairs
    qs = seen["qsel"][list(heads), ll].numpy().astype(np.float64)
    sk = seen["sk"][g, 0].numpy().astype(np.float64)
    mi = seen["meta"][g].numpy().astype(np.float64)
    for name, lo_, hi_ in (
            ("qb4", np.floor(mi[:, 0] / 16) * 16, np.ceil(mi[:, 1] / 16) * 16),
            ("qbc2", np.repeat(np.minimum.reduceat(mi[:, 0], np.arange(0, len(mi), 2)), 2,
                               0)[:len(mi)],
             np.repeat(np.maximum.reduceat(mi[:, 1], np.arange(0, len(mi), 2)), 2,
                       0)[:len(mi)])):
        want = (np.clip(qs, 0, None) @ (hi_ * sk).T + np.clip(qs, None, 0) @ (lo_ * sk).T
                ).sum(0)[pages]
        got = seen["cheap"][name][g, ll].numpy()[pages]
        assert np.allclose(got, want, rtol=1e-4, atol=1e-4)
        # a bound from rounded-out or merged min/max is never below the full bound
        assert (got >= r["score"][g, ll].numpy()[pages] - 1e-3).all()


def test_sdpa_dense_kernel_matches_eager(qkv) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    for cfg in (dict(prefill="dense"), dict(prefill="dense", sparse_tail=24),
                dict(exact=True)):
        e, _ = run(qkv, tiers="8:2,4:2", q_chunk=64, **cfg)
        s_, st = run(qkv, tiers="8:2,4:2", q_chunk=64, dense_kernel="sdpa", **cfg)
        assert torch.allclose(e, s_, atol=1e-5) and st["dense_kernel"] == "sdpa"
    # a decode row (q_len 1 at the last position) of the exact reference: the mask path
    p = ScaledPageAttention(tiers="8:2", exact=True, dense_kernel="sdpa")
    p.prepare(MOD)
    o1, _ = p.attention(MOD, q[:, :, -1:], k, v, mask[:, :, -1:], scaling=0.125)
    assert torch.allclose(o1, ref[:, -1:], atol=1e-5)
    with pytest.raises(ValueError):
        ScaledPageAttention(dense_kernel="flash")


def test_plane_read_bytes_by_hand() -> None:
    # T = 16, D = 128: a plane is 512 B; an 8-bit page after one ranking plane: 3 key
    # planes, 4 value planes, 32 B of scales
    assert sp.plane_read_bytes(8, 8, 1, 16, 128) == 3 * 512 + 4 * 512 + 32
    assert sp.plane_read_bytes(4, 4, 2, 16, 128) == 0 + 2 * 512 + 32
    assert sp.plane_fetch_bytes(100, [(8, 8), (4, 4)], 1, 4, 16, 128, True) == (
        25600 + 4 * 512 + (7 * 512 + 32) + (3 * 512 + 32))
    assert sp.plane_fetch_bytes(10, [], 2, 0, 16, 128, False) == 10 * 1024


@pytest.mark.parametrize("cfg", [dict(rank_widen=2), dict(rank_widen=0),
                                 dict(rank_widen=2, rank_planes=2, key_levels="page")])
def test_plane_selection_is_causal_and_prices_the_ranking(qkv, cfg) -> None:
    test_teacher_forcing_is_causal(qkv, dict(mode="page", tiers="8:2,4:2", rank="planes",
                                             **cfg))
    q, k, v, mask = qkv
    p = ScaledPageAttention(tiers="8:2,4:2", rank="planes", **cfg)
    p.prepare(MOD)
    p.attention(MOD, q[:, :, -1:], k, v, None, scaling=0.125)  # position 199
    st = p.stats()
    assert p.traffic_invariants(st, dense=False) == []
    ncand, d = 11, 64  # pages 1 to 11 (page 0 is the sink, page 12 the newest)
    pl = cfg.get("rank_planes", 1)
    lv = cfg.get("key_levels") == "page"
    w = 2 * 4 if cfg["rank_widen"] else 0
    want = sp.plane_fetch_bytes(ncand, [(8, 8)] * 2 + [(4, 4)] * 2, pl, w, 16, d, lv)
    want += 2 * (2 * 16 * d + 32)  # the sink and the newest page, read whole at 8 bits
    assert st["bytes_per_fetch"] == pytest.approx(want)
    assert st["mean_request_rounds"] == (3 if cfg["rank_widen"] else 2)
    if not cfg["rank_widen"] and not lv:
        assert st["meta_bytes_per_fetch"] == 0
    assert st["plane_bytes_per_fetch"] == sp.plane_bytes(16, d, pl) * min(w or ncand, ncand)


def test_plane_selection_is_the_golden_two_stage(qkv, monkeypatch) -> None:
    seen = {}
    orig = ScaledPageAttention._reselect

    def spy(self, r, score, blocks, groups):
        out = orig(self, r, score, blocks, groups)
        seen.update(r=r, score=score, out=out)
        return out

    monkeypatch.setattr(ScaledPageAttention, "_reselect", spy)
    q, k, v, mask = qkv
    p = ScaledPageAttention(tiers="8:1,4:2", rank="planes", rank_widen=2)
    p.prepare(MOD)
    p.attention(MOD, q[:, :, -1:], k, v, None, scaling=0.125)
    r, out = seen["r"], seen["out"]
    for g in range(2):
        cand = r["cand"][g, 0].numpy()
        pages = np.nonzero(cand)[0]
        bound = r["score"][g, 0].numpy()[pages]
        approx = seen["score"][g, 0].numpy()[pages]
        # the policy masks the pages outside the bound's top 6 with -inf; the golden
        # function takes them as they are and must pick the same three
        sel = sp.two_stage(bound, np.where(np.isfinite(approx), approx, -1e30), 3, 2)
        got = np.nonzero(out["sel"][g, 0].numpy())[0] // 16
        assert sorted(pages[sel].tolist()) == sorted(set(got.tolist()) & set(pages.tolist()))


# --------------------------------------------------------------------------- clustered pages
def test_centroid_golden_by_hand() -> None:
    cent = np.array([[0.5, -0.25], [0.1, 0.2]])
    sk = np.array([0.01, 0.005])
    codes, s = sp.centroid_int8(cent, sk)  # cent / sk = [[50, -50], [10, 40]]: absmax 50
    assert s == pytest.approx(50 / 127)
    assert codes.tolist() == [[127, -127], [25, 102]]  # 25.4 -> 25, 101.6 -> 102
    q = np.array([[1, 2], [3, -1]])  # the frame's sum is [4, 1]
    assert sp.centroid_score(q, codes).tolist() == [4 * 127 - 127, 4 * 25 + 102]
    assert sp.centroid_int8(np.zeros((2, 2)), sk)[1] == 1.0


def test_boundary_tail_and_budget_golden_by_hand() -> None:
    assert sp.cluster_boundary(130) == 128 and sp.cluster_boundary(63) == 0
    assert sp.tail_pages(200, 128) == 5 and sp.tail_pages(128, 128) == 1
    assert sp.tail_pages(127, 128) == 0
    # Quest at pos 1000, 16 pages: 61 candidates (page 62 is the newest, page 0 the sink)
    assert sp.quest_fetch_bytes(1000, 16) == 256 * 61 + 18 * 4128
    assert sp.quest_fetch_bytes(100, 16) == 7 * 4128  # 5 candidates: all read, no metadata
    assert sp.quest_fetch_bytes(10, 16) == 4128  # the newest page only
    t = ((8, 2), (4, 100))
    assert sp.fit_tiers(10000, t, (4128, 2336)) == (2, 0)
    assert sp.fit_tiers(20000, t, (4128, 2336)) == (2, 5)
    assert sp.fit_tiers(-5, t, (4128, 2336)) == (0, 0)
    u = ((8, 65536),)
    assert sp.budget_tiers(50000, 5, 8256, 128, u, (4128,)) == ((10,), False)
    assert sp.budget_tiers(50000, 20, 8256, 128, u, (4128,)) == ((9,), True)
    assert sp.budget_tiers(9000, 400, 8256, 128, u, (4128,)) == ((0,), True)
    m = sp.kmeans_macs(64, 4, 128, 16)
    assert m == {"normalise": 8192, "per_iteration": 40960, "total": 8192 + 16 * 40960}


def test_quest_fetch_bytes_is_the_policy_count(qkv) -> None:
    _, st = run(qkv, mode="page", tiers="8:3")
    want = np.mean([sp.quest_fetch_bytes(p, 3, 16, 64) for p in range(L)])
    assert st["bytes_per_fetch"] == pytest.approx(want)


def test_budget_in_page_mode_is_the_fixed_read(qkv) -> None:
    ref, st = run(qkv, mode="page", tiers="8:3")
    out, sb = run(qkv, mode="page", tiers="8:65536", budget=3)
    assert torch.equal(out, ref)
    for k in ("bytes_per_fetch", "k_bytes_per_fetch", "meta_bytes_per_fetch",
              "blocks_b8_per_fetch", "mass_captured", "rows_sparse"):
        assert sb[k] == pytest.approx(st[k]), k
    assert sb["budget_bytes_per_fetch"] == pytest.approx(sb["bytes_per_fetch"])
    assert sb["mean_budget_over_rows"] == 0 and sb["budget"] == 3


CL = dict(mode="cluster", centroid="int8", prefill="dense", sparse_tail=80, q_chunk=32)


def test_budget_on_clustered_pages_row_by_row(qkv, monkeypatch) -> None:
    seen = []
    orig = ScaledPageAttention._fit_budget

    def spy(self, r, pos, blocks, groups):
        out = orig(self, r, pos, blocks, groups)
        seen.append((pos.clone(), r["n_cand"].clone(), out["counts"].clone(),
                     out["sel"].clone(), self._dense_start(pos, blocks.usize)))
        return out

    monkeypatch.setattr(ScaledPageAttention, "_fit_budget", spy)
    tiers = "8:1,4:65536"
    _, st = run(qkv, tiers=tiers, budget=8, key_levels="page", cluster_at="prefill", **CL)
    assert seen and st["bytes_per_fetch"] <= st["budget_bytes_per_fetch"] + 1e-9
    assert st["mean_budget_over_rows"] == 0
    d, blk = 64, 16
    costs = (sp.page_bytes(blk, d, 8) + 2 * d, sp.page_bytes(blk, d, 4) + 2 * d)
    for pos, nc, counts, sel, ds in seen:
        for i, p in enumerate(pos.tolist()):
            fixed = (sp.tail_pages(p, int(ds[i]), blk) + 1) * sp.page_bytes(blk, d, 8)
            want, _ = sp.budget_tiers(sp.quest_fetch_bytes(p, 8, blk, d), int(nc[0, i]),
                                      fixed, d, sp.parse_tiers(tiers), costs)
            assert tuple(int(c) for c in counts[0, i]) == want
            got = int(sel[0, i].sum()) // blk  # selected pages of KV head 0 (16 slots each)
            assert got == min(sum(want), int(nc[0, i]))
    # the budget's own bytes: clustered metadata is D per candidate, levels 2 D per page
    assert st["level_bytes_per_fetch"] > 0
    # a budget the always-read tail alone exceeds: those rows are counted, nothing selected
    seen.clear()
    _, over = run(qkv, tiers=tiers, budget=4, key_levels="page", cluster_at="prefill", **CL)
    assert over["mean_budget_over_rows"] > 0


def test_cluster_at_prefill_keeps_the_tail_unclustered(qkv) -> None:
    q, k, v, mask = qkv
    _, st = run(qkv, tiers="8:2,4:4", cluster_at="prefill", **CL)
    # boundary: the first sparse row is 120, so only segment 0 is clustered and the tail
    # starts at 64 * (120 // 64) = 64 for every sparse row (120 .. 199)
    rows = range(L - 80, L)
    c = sp.cluster_boundary(L - 80)
    assert c == 64
    assert st["tail_pages_per_fetch"] == pytest.approx(
        np.mean([sp.tail_pages(p, c) for p in rows]))
    assert st["sink_pages_per_fetch"] == pytest.approx(1.0)
    _, seg = run(qkv, tiers="8:2,4:4", **CL)
    assert seg["tail_pages_per_fetch"] == pytest.approx(
        np.mean([sp.tail_pages(p, 64 * (p // 64)) for p in rows]))
    assert st["mean_cluster_steps"] >= 1 and st["cluster_steps_max"] <= 16
    # the pieces of a fetch: selected pages plus the always-read ones
    for s_ in (st, seg):
        fixed = (s_["tail_pages_per_fetch"] + s_["sink_pages_per_fetch"]) * 16 * 64
        assert s_["k_bytes_per_fetch"] == pytest.approx(s_["sel_k_bytes_per_fetch"] + fixed)
        assert s_["v_bytes_per_fetch"] == pytest.approx(s_["sel_v_bytes_per_fetch"] + fixed)
    # decode after the prefill: the boundary stays, the new token joins the tail
    p = ScaledPageAttention(tiers="8:2,4:4", cluster_at="prefill", **CL)
    p.prepare(MOD)
    try:
        n0 = 150
        p.attention(MOD, q[:, :, :n0], k[:, :, :n0], v[:, :, :n0], mask[..., :n0, :n0],
                    scaling=0.125)
        assert p._boundary == n0 - 80
        p.attention(MOD, q[:, :, n0:n0 + 1], k[:, :, :n0 + 1], v[:, :, :n0 + 1], None,
                    scaling=0.125)
        assert p._boundary == n0 - 80
    finally:
        p.restore(MOD)


@pytest.mark.parametrize("cfg", [dict(tiers="8:1,4:1", cluster_at="prefill", **CL),
                                 dict(tiers="8:1,4:65536", budget=3, key_levels="page",
                                      cluster_at="prefill", **CL)])
def test_clustered_options_are_causal(qkv, cfg) -> None:
    test_teacher_forcing_is_causal(qkv, cfg)


def test_int8_centroids_are_scored_as_integers(qkv, monkeypatch) -> None:
    seen = {}
    orig = ScaledPageAttention._select

    def spy(self, qf, kf, pos, blocks, groups, meta, p_dense):
        r = orig(self, qf, kf, pos, blocks, groups, meta, p_dense)
        seen.update(qf=qf, meta=meta, blocks=blocks, sk=self._cur["sk"], r=r, groups=groups)
        return r

    monkeypatch.setattr(ScaledPageAttention, "_select", spy)
    run(qkv, mode="cluster", tiers="8:2,4:4", centroid="int8")
    b, g = seen["blocks"], 1
    codes, _ = sp.centroid_int8(b.meta[g].numpy(), seen["sk"][g, 0].numpy())
    assert np.array_equal(seen["meta"][g].numpy().astype(np.int64), codes)
    qf = seen["qf"].numpy()
    assert np.array_equal(qf, np.round(qf)) and np.abs(qf).max() <= 127
    groups, ll = seen["groups"], L - 1
    heads = list(range(g * groups, (g + 1) * groups))
    cand = seen["r"]["cand"][g, ll].numpy()
    want = sp.centroid_score(qf[heads, ll].astype(np.int64), codes)[cand]
    assert np.array_equal(seen["r"]["score"][g, ll].numpy()[cand].astype(np.int64), want)


def test_rank_statistics_of_centroids(qkv, monkeypatch) -> None:
    monkeypatch.setattr(ScaledPageAttention, "MIN_CAND", 4)
    _, st = run(qkv, mode="cluster", tiers="8:2,4:4", centroid="int8", rank_stats=True,
                mass_stats=True)
    assert st["mean_rq_sp_cent"] == pytest.approx(st["mean_pm_spearman"])
    assert st["mean_rq_cap8_cent"] == pytest.approx(st["mean_pm_cap_pred_8"])
    assert st["mean_rq_cap8_oracle"] == pytest.approx(st["mean_pm_cap_oracle_8"])
    assert "mean_rq_sp_qb" not in st
    for k in ("rq_sp_cent", "rq_cap16_cent", "rq_sp_cent_c64", "budget_bytes_per_fetch",
              "tail_pages_per_fetch", "sel_k_bytes_per_fetch", "cluster_steps"):
        assert k in ScaledPageAttention.record_stats


def test_kmeans_steps_per_segment() -> None:
    from tmi_studies.block_topk import cosine_kmeans

    keys = torch.randn(2, 5, 64, 32, generator=torch.Generator().manual_seed(3))
    steps: list = []
    lab, cent = cosine_kmeans(keys, 4, 16, 0, False, steps)
    st = steps[0]
    assert st.shape == (2, 5) and int(st.min()) >= 2 and int(st.max()) <= 16
    lab2, _ = cosine_kmeans(keys, 4, int(st.max()), 0, False)  # converged by then
    assert torch.equal(lab, lab2)


def test_clustered_options_are_checked() -> None:
    with pytest.raises(ValueError):
        ScaledPageAttention(mode="page", cluster_at="prefill", prefill="dense")
    with pytest.raises(ValueError):
        ScaledPageAttention(mode="cluster", cluster_at="prefill")  # prefill sparse
    with pytest.raises(ValueError):
        ScaledPageAttention(budget=4, rank="oracle")
    with pytest.raises(ValueError):
        ScaledPageAttention(budget=4, mode="page", key_levels="page")
    with pytest.raises(ValueError):
        ScaledPageAttention(mode="cluster", centroid="int8", cluster_meta="max")


@pytest.mark.parametrize("jump", [40, 100, 600, 4000])
def test_online_floors_a_large_rise_as_the_unit_does(jump) -> None:
    """The online recurrence shifts the running sums right (floor) by every rise of the
    reference; the contract and RTL saturate the shift at 63, an arithmetic (sign-fill)
    shift: a negative sum becomes -1, a non-negative one 0. Before the fix ``_online``
    divided by exp2(d) in float64, which is +inf for d >= 1024, and floor(-x / inf) = 0.
    Two pages: page 0 at reference -jump with negative values, page 1 at +jump with zero
    values; expected (by the rule, written out): acc = -1, den = 16 * exp2_neg(0)."""
    from tmi_studies.units import spa_core

    pol = ScaledPageAttention(mode="page", tiers="8:2")
    t, d, s = 16, 4, 32
    fy = float(1 << spa_core.FY)
    y = torch.cat([torch.full((t,), -jump * fy), torch.full((t,), jump * fy)])
    y = y.double().reshape(1, 1, s)
    vi = torch.zeros(1, s, d)
    vi[0, :t] = -100.0
    pol._cur = {"ki": torch.zeros(1, s, d), "vb": {8: vi}}
    blocks = SimpleNamespace(blk_of=torch.tensor([[0] * t + [1] * t]),
                             off_of=torch.tensor([list(range(t)) * 2]), nbk=2)
    att = torch.ones(1, 1, s, dtype=torch.bool)
    sv16 = torch.full((1, 1, s), 1000.0, dtype=torch.float64)
    vbits = torch.full((1, 1, s), 8, dtype=torch.long)
    _, acc, den = pol._online(y, att, sv16, vbits, 1, blocks)
    e0 = int(spa_core.exp2_neg(np.array([0]), 0, pol.exp_w, pol.exp_f)[0])
    acc0 = -100 * 1000 * t * e0  # page 0's sum before the rise, negative
    up = min(2 * jump, 63)
    assert acc[0, 0].tolist() == [float(acc0 >> up)] * d
    assert float(den[0, 0, 0]) == float(((t * e0) >> up) + t * e0)
