"""The HBM-only memory map (contract 2.1, C9 as revised 2026-11-27, option A): no DDR
master; no buffer beside a weight port; the toys unshared; the l1b map is the plan's
(`asp memplan hw/layout/memplan_l1b.toml --card hw/layout/u280_hbm_shared.toml --link`)."""

from __future__ import annotations

import collections

import dk_config as C
import dk_pack

# m2 (2026-11-28): weights 0..13 and the small buffers under SLR0's left half, weights
# 14..21 and the K/V ports under its right
L1B_LINK = ([f"sp=dk_top_1.w_{k}:HBM[{k}]" for k in range(14)]
            + ["sp=dk_top_1.sba:HBM[14]", "sp=dk_top_1.sbb:HBM[15]"]
            + [f"sp=dk_top_1.w_{k}:HBM[{k + 2}]" for k in range(14, 22)]
            + [f"sp=dk_top_1.kv_{j}:HBM[{24 + j}]" for j in range(8)])
# m1: the binding of the bitstreams built before the rebinding
L1B_LINK_M1 = ([f"sp=dk_top_1.w_{k}:HBM[{k}]" for k in range(22)]
               + ["sp=dk_top_1.sba:HBM[22]", "sp=dk_top_1.sbb:HBM[23]"]
               + [f"sp=dk_top_1.kv_{j}:HBM[{24 + j}]" for j in range(8)])
POINTS = ("toy-B", "toy-D", "l1b")


def test_every_point_fits_the_platforms_masters():
    """At most 32 HBM masters at every point: the memory subsystem's 33 ports less its own
    port 0, "ERROR: [VPL-1] You have run out of port connections on /hmss_0. All 33
    connections are used" (v++, the skeleton's links 2 and 3); a master on a shared channel
    takes a port too, so none shares one."""
    for name in POINTS:
        cfg = C.get(name)
        m = dk_pack.hbm_map(cfg)
        assert len(m) <= dk_pack.HBM_MASTERS_MAX == 32, name
        assert len(m) == cfg.P + cfg.N_KV + 2 == len(set(m.values())), name
    assert len(dk_pack.hbm_map(C.get("l1b"))) == 32


def test_the_master_count_is_refused_above_the_limit():
    import dataclasses

    import pytest

    cfg = C.get("l1b")
    big = dataclasses.replace(cfg, p={**cfg.p, "P": 23})
    with pytest.raises(ValueError, match="HBM masters"):
        dk_pack.hbm_map(big)


def test_no_channel_is_shared():
    for name in POINTS:
        m = dk_pack.hbm_map(C.get(name))
        assert max(collections.Counter(m.values()).values()) == 1, name


def test_l1b_is_the_plans_map():
    cfg = C.get("l1b")
    assert cfg.P == 22
    assert sorted(dk_pack.link_lines(cfg)) == sorted(L1B_LINK)


def test_small_regions():
    """``sba``: embedding (128,256 rows of 32 + 2,048 bytes), forced tokens, gains, kvtab,
    4 KiB aligned, inside one pseudo-channel; ``sbb``: rope, stat, then the dump, alone on
    its channel: the level-2 dump of 512 steps fits."""
    cfg = C.get("l1b")
    r = dk_pack.small_regions(cfg)
    assert [r[n]["base"] for n in dk_pack.SBA_REGIONS] == [0, 266_772_480, 267_034_624,
                                                           267_304_960]
    assert r["emb"]["bytes"] == 266_772_480 and r["kvtab"]["base"] + r["kvtab"]["bytes"] \
        <= dk_pack.PC_BYTES
    assert [r[n]["base"] for n in dk_pack.SBB_REGIONS] == [0, 16_777_216, 16_781_312]
    assert r["dump"]["base"] + r["dump"]["bytes"] <= dk_pack.PC_BYTES
    assert all(v["base"] % 4096 == 0 for v in r.values())
    assert {v["client"] for v in r.values()} == {"e_rd", "g_rd", "t_rd", "r_rd", "dk_seq",
                                                 "d_probe"}


def test_l1b_reference_manifests_name_their_classes():
    """The l1b reference manifests (dense and the sparse call) name emulator classes bound
    to the calibrated export by its digest (constructing them loads 1.8 GB: not here)."""
    import dk_emu as E
    import dk_run as R

    for fn, cls in (("system_l1b_unit.toml", "DkEmulatorUnitL1b"),
                    ("system_l1b_sparse.toml", "DkEmulatorSparseL1b")):
        m = R.manifest(fn)
        assert m.emulator == f"../dk_emu.py:{cls}"  # model/systems/ -> model/ and m.name == "decode-kernel-l1b"
    assert E.DkEmulatorSparseL1b.SPARSE["n_prompt"] == 2048
    assert len(E.L1B_TENSORS_SHA256) == 64


def test_response_depths_cover_the_largest_response():
    """3.10's order rule: every response stream holds its client's largest response (at
    l1b: e_rd 66, g_rd 257, t_rd 161, r_rd 9 words; the writers' status word)."""
    assert dk_pack.sb_rsp_words(C.get("l1b")) == {"e_rd": 66, "g_rd": 257, "t_rd": 161,
                                                   "r_rd": 9, "d_probe": 1, "dk_seq": 1}
    assert dk_pack.sb_rsp_words(C.get("toy-D"))["g_rd"] == 65


def test_a_calls_rope_rows_start_at_pos0():
    """Contract 3.4 (row = step): a call's ``rope`` region holds rows ``pos0`` to ``pos0 +
    n_steps - 1`` of the packer's table at offset 0, so ``r_rd``'s row ``s`` is position
    ``pos0 + s``; a call past ``MAX_POS`` is refused; the region holds any call."""
    import numpy as np
    import pytest

    cfg = C.get("toy-D")
    HD = cfg.HEAD_DIM
    table = (np.arange(cfg.MAX_POS * HD, dtype="<f4")).tobytes()
    rows = np.frombuffer(dk_pack.rope_rows(table, cfg, 1610, 8), "<f4").reshape(-1, HD)
    assert rows.shape == (8, HD) and all(rows[s, 0] == (1610 + s) * HD for s in range(8))
    assert dk_pack.rope_rows(table, cfg, 0, 3) == table[:3 * HD * 4]
    with pytest.raises(ValueError):
        dk_pack.rope_rows(table, cfg, cfg.MAX_POS - 2, 3)
    assert dk_pack.small_regions(cfg)["rope"]["bytes"] == cfg.MAX_POS * HD * 4


def test_the_map_variants():
    """m2 is l1b's binding; m1 stays reproducible (the bitstreams built before it); the
    12-master toys keep m1, and m2 refuses a point with too few weight lanes."""
    import pytest

    cfg = C.get("l1b")
    assert sorted(dk_pack.link_lines(cfg, variant="m1")) == sorted(L1B_LINK_M1)
    m = dk_pack.hbm_map(cfg)
    left = [b for b, pc in m.items() if pc < dk_pack.HBM_HALF]
    assert sorted(left) == sorted([f"w_{k}" for k in range(14)] + ["sba", "sbb"])
    for name in ("toy-B", "toy-D"):
        t = C.get(name)
        assert dk_pack.hbm_map(t) == dk_pack.hbm_map(t, "m1")
        with pytest.raises(ValueError):
            dk_pack.hbm_map(t, "m2")
