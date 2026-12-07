"""What a sink-mode or throttled ``bit_exact`` rests on: the
XOR-folded Fletcher checksum, which cannot see lane order inside a beat. The limits stated
in ``model/checksum.py`` hold, ``judge`` says the basis of every verdict, and the record's
note carries it, so no record claims more than the checksum shows."""

import random

from agentsparse import results
from agentsparse.harness.memory_path import records as mp_records
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import checksum, config, passthrough
from agentsparse.harness.stream.model import checksum as st_checksum

P = config.params()


def _beats(n, bb, seed=1):
    rng = random.Random(seed)
    return [bytes(rng.randrange(256) for _ in range(bb)) for _ in range(n)]


def _swap_words(beat, i, j):
    w = [beat[k:k + 4] for k in range(0, len(beat), 4)]
    w[i], w[j] = w[j], w[i]
    return b"".join(w)


def test_the_stated_blind_spots_of_the_memory_path_checksum_hold():
    bb = 32
    beats = _beats(16, bb)
    good = b"".join(beats)
    ref = checksum.fletcher64(good, bb)
    swapped = b"".join(_swap_words(b, 0, 1) for b in beats)  # 32-bit lanes swapped
    assert swapped != good and checksum.fletcher64(swapped, bb) == ref
    halves = b"".join(b[8:16] + b[:8] + b[16:] for b in beats)  # 64-bit halves swapped
    assert halves != good and checksum.fletcher64(halves, bb) == ref
    two = bytearray(good)
    two[0] ^= 0x10  # the same bit in two words of the first beat
    two[4] ^= 0x10
    assert bytes(two) != good and checksum.fletcher64(bytes(two), bb) == ref
    # what it does see: one flipped bit, and two beats out of order
    one = bytearray(good)
    one[0] ^= 1
    assert checksum.fletcher64(bytes(one), bb) != ref
    order = b"".join([beats[1], beats[0], *beats[2:]])
    assert checksum.fletcher64(order, bb) != ref


def test_the_stated_blind_spot_of_the_stream_checksum_holds():
    words = [random.Random(k).getrandbits(64) for k in range(32)]
    flip = [(w >> 32) | ((w & 0xFFFFFFFF) << 32) for w in words]  # halves swapped
    assert flip != words and st_checksum.fletcher(flip, 64) == st_checksum.fletcher(words, 64)


def test_judge_states_the_basis_and_the_record_carries_it(tmp_path):
    job = passthrough.job({"beats": 8, "seed": 1}, P)
    counters = {k: 0 for k in config.COUNTERS}
    counters.update(out_beats=job.out_beats(P), requests=1, beats_requested=8,
                    beats_delivered=8, busy_cycles=100)
    raw = {"counters": counters, "checksum": job.checksum(P),
           "scratch": protocol.SCRATCH_TEST}
    sink = protocol.judge(job, raw, P, "sink", None)
    assert sink["bit_exact"] and sink["bit_exact_basis"].startswith("checksum-equal only")
    drain = protocol.judge(job, raw, P, "drain", job.expected)
    assert "byte for byte" in drain["bit_exact_basis"]
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    sink["role"] = "baseline"
    mp_records.record_run(tmp_path, sink, {"beats": 8, "mode": "sink"}, P, tier="fpga",
                          tools={})
    (rec,) = results.load(tmp_path)
    assert rec["metrics"]["bit_exact"]["value"] is True
    assert "bit_exact: checksum-equal only" in rec["note"]


# ── the PROPOSED fold (Docs proposal 50; a model only, no RTL computes it) ─────────────

M32 = 0xFFFFFFFF


def _rotl(x, r):
    r %= 32
    return ((x << r) | (x >> (32 - r))) & M32 if r else x


def _rev(x):
    return int(f"{x:032b}"[::-1], 2)


def rot_fold(beat):
    """The first proposal: word k rotated left by k bits (repeats every 32 words)."""
    acc = 0
    for k in range(len(beat) // 4):
        acc ^= _rotl(int.from_bytes(beat[4 * k:4 * k + 4], "little"), k)
    return acc


def proposed_fold(beat):
    """The proposal as corrected: word k rotated by k mod 32, and bit-reversed when k div
    32 is odd, so lanes 32 apart (2048-bit outputs: BEAT_W 512 x OUT_BEATS 4 = 64 lanes)
    fold differently; still wiring only."""
    acc = 0
    for k in range(len(beat) // 4):
        w = int.from_bytes(beat[4 * k:4 * k + 4], "little")
        acc ^= _rotl(_rev(w) if (k // 32) % 2 else w, k)
    return acc


def _fl(stream, bb, fold):
    s1 = s2 = 0
    for i in range(0, len(stream), bb):
        s1 = (s1 + fold(stream[i:i + bb])) & M32
        s2 = (s2 + s1) & M32
    return (s2 << 32) | s1


def test_the_proposed_fold_sees_the_reported_cases_and_lanes_32_apart():
    assert config.params({"BEAT_W": 512, "OUT_BEATS": 4})["OUT_W"] == 2048  # 64 lanes allowed
    for bb in (32, 256):  # 256-bit and 2048-bit outputs
        beats = _beats(8, bb, seed=bb)
        good = b"".join(beats)
        ref = _fl(good, bb, proposed_fold)
        cases = {"swap 0,1": b"".join(_swap_words(b, 0, 1) for b in beats),
                 "64-bit halves": b"".join(b[8:16] + b[:8] + b[16:] for b in beats)}
        two = bytearray(good)
        two[0] ^= 0x10
        two[4] ^= 0x10
        cases["same bit in two lanes"] = bytes(two)
        if bb == 256:
            cases["swap 0,32"] = b"".join(_swap_words(b, 0, 32) for b in beats)
            cases["swap 5,37"] = b"".join(_swap_words(b, 5, 37) for b in beats)
            cases["1024-bit halves"] = b"".join(b[128:] + b[:128] for b in beats)
            # the plain rotation repeats every 32 lanes: it misses lanes 32 apart
            assert _fl(cases["swap 0,32"], bb, rot_fold) == _fl(good, bb, rot_fold)
        for name, bad in cases.items():
            assert bad != good and _fl(bad, bb, proposed_fold) != ref, (bb, name)


def test_what_the_proposed_fold_still_misses():
    """Stated in the proposal: lanes whose difference survives the rotation (an all-zero
    lane swapped with an all-ones lane, at any distance), and errors built to cancel."""
    zero, ones = bytes(4), b"\xff" * 4
    beat = zero + ones + bytes(24)
    swapped = ones + zero + bytes(24)
    assert _fl(beat, 32, proposed_fold) == _fl(swapped, 32, proposed_fold)
    good = bytearray(_beats(1, 32)[0])
    bad = bytearray(good)
    bad[0] ^= 0x01  # bit 0 of lane 0 ...
    w1 = int.from_bytes(bad[4:8], "little") ^ (1 << 31)  # ... and bit 31 of lane 1: both
    bad[4:8] = w1.to_bytes(4, "little")  # land on fold bit 0 after the rotation by 1
    assert _fl(bytes(bad), 32, proposed_fold) == _fl(bytes(good), 32, proposed_fold)
