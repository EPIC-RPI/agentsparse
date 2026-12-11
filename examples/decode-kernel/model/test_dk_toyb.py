"""toy-B: the stand-in kernel passes the system check against dk_emu, every block exact,
with every default control caught; each planted defect fails at the step and layer it
was planted (or at the judgment it breaks)."""

from __future__ import annotations

import pytest

import dk_make_runs as MR
import dk_pack
import dk_run as R
import dk_standin as S
from agentsparse.bridge.system import check

STEPS = 16


def _run(m, emu, images, tmp_path, seed=1, steps=STEPS, bits=8, defects=None, taps=True):
    sf = R.write_state(tmp_path / f"state{seed}.npz",
                       emu.prefill(R.prompt_tokens(seed, emu.cfg.VOCAB)))
    out = tmp_path / f"run{seed}"
    S.write_run(images, emu.cfg, bits, m, sf, steps, out, defects=defects, taps=taps)
    return out


@pytest.mark.parametrize("seed", [1, 2])
def test_clean_runs_pass_exactly_with_controls(toyb, tmp_path, seed):
    m, emu, images, _ = toyb
    out = check.check_run(m, _run(m, emu, images, tmp_path, seed, steps=32))
    mt = out.doc["metrics"]
    assert out.verdict == "PASS", out.lines
    assert mt["blocks_exact"] == mt["blocks_checked"] == 64 and mt["ties"] == 0
    assert mt["controls"] == mt["controls_caught"] == 5
    assert mt["bit_exact"]


def test_clean_run_without_taps_passes(toyb, tmp_path):
    m, emu, images, _ = toyb
    out = check.check_run(m, _run(m, emu, images, tmp_path, 4, taps=False))
    assert out.verdict == "PASS WITH GAPS", out.lines        # optional taps missing
    assert out.doc["metrics"]["blocks_failed"] == 0


def test_a4_mode_passes(toyb_a4, tmp_path):
    m, emu, images = toyb_a4
    out = check.check_run(m, _run(m, emu, images, tmp_path, 3, bits=4))
    assert out.verdict == "PASS", out.lines


def _first_fail(out):
    b = [x for x in out.doc["blocks"] if x["verdict"] == "fail"]
    return (b[0]["step"], b[0]["layer"], b[0]["failed"]) if b else None


#: what a K/V or attention defect first shows: an append, or a zero point or code
#: downstream (the check compares a layer's zero points before its codes)
KV_SEEN = {"k_new", "v_new", "sv_new", "q_codes", "o_in_z", "o_in_codes", "mlp_in_z",
           "down_in_z", "attn_in_z"}


def _fails_at(out, step, layer, seen):
    ff = _first_fail(out)
    return ff is not None and ff[:2] == (step, layer) and ff[2] in seen


def test_lane_swap_fails_at_step_0_layer_1(toyb, tmp_path):
    m, emu, images, index = toyb
    r, a, b = MR.lane_pick(emu, "qkv", 1, 5)
    im = dk_pack.swap_lanes(images, index, emu.cfg, "qkv", 1, r, a, b)
    out = check.check_run(m, _run(m, emu, im, tmp_path), controls="none")
    assert not out.ok and _first_fail(out)[:2] == (0, 1), out.lines


def test_truncation_fails_where_planted(toyb, tmp_path):
    m, emu, images, _ = toyb
    d = S.Defects(round_mode=("down_in_quant", "trunc", 3, 1))
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=d), controls="none")
    assert _fails_at(out, 3, 1, {"down_in_codes"}), out.lines


def test_dropped_append_fails_where_planted(toyb, tmp_path):
    m, emu, images, _ = toyb
    d = S.Defects(drop_append=(5, 0))
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=d), controls="none")
    assert _fails_at(out, 5, 0, KV_SEEN), out.lines
    assert [b["step"] for b in out.doc["blocks"] if b["verdict"] == "fail"] == [5]


def test_rotary_off_by_one_fails_where_planted(toyb, tmp_path):
    m, emu, images, _ = toyb
    d = S.Defects(rope_shift=(7, 1))
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=d), controls="none")
    assert _fails_at(out, 7, 0, KV_SEEN), out.lines


def test_guarded_prompt_write_fails(toyb, tmp_path):
    m, emu, images, _ = toyb
    out = check.check_run(m, _run(m, emu, images, tmp_path,
                                  defects=S.Defects(corrupt_prompt=True)), controls="none")
    assert not out.ok and out.doc["metrics"]["guard_bytes_changed"] == 1


@pytest.mark.parametrize("declared", [True, False])
def test_forced_tokens(toyb, tmp_path, declared):
    """the kernel study's question log, F6, closed by the framework (R1c): a forced-token run declared in run.json
    is a soft pass that says so; an undeclared one fails at its step inputs."""
    m, emu, images, _ = toyb
    forced = [(7 * s + 3) % 512 for s in range(STEPS)]
    sf = R.write_state(tmp_path / "s.npz", emu.prefill(R.prompt_tokens(1, 512)))
    S.write_run(images, emu.cfg, 8, m, sf, STEPS, tmp_path / "f",
                defects=S.Defects(forced=forced), declare_forced=declared)
    out = check.check_run(m, tmp_path / "f")
    assert out.doc["metrics"]["blocks_failed"] == 0
    if declared:
        assert out.ok and out.verdict.startswith("PASS, FORCED TOKENS"), out.lines
    else:
        assert not out.ok and any("does not declare forced tokens" in f
                                  for f in out.doc["failures"]), out.doc["failures"]


def test_toyb_cannot_see_a_30_bit_block_accumulator(toyb, tmp_path):
    """The review's finding S4(a), kept as a test of what toy-B cannot reach (toy-D can)."""
    m, emu, images, _ = toyb
    d = S.Defects(acc_bits=30, acc_head=False)
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=d), controls="none")
    assert out.ok and out.doc["metrics"]["blocks_failed"] == 0


def test_stand_in_refuses_a_misaligned_stream(toyb):
    _, emu, images, _ = toyb
    bad = dict(images)
    bad["w_port0"] = images["w_port0"][32:] + bytes(32)
    with pytest.raises(RuntimeError, match="status 2"):
        S.StandIn(bad, emu.cfg)
