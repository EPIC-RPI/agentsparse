"""toy-D (a review): what toy-B cannot reach. Clean runs pass exactly with
padding rows and HEAD_DIM 64 and the K/V history as image bytes; an accumulator wrapped
to 30 bits fails (it passed at toy-B); a padding row leaking into the next matrix, value
bytes in two's complement, and an unstrobed sv beat fail where planted."""

from __future__ import annotations

import pytest

import dk_run as R
import dk_standin as S
from agentsparse.bridge.system import check

STEPS = 4


def _run(m, emu, images, tmp_path, seed=1, steps=STEPS, defects=None):
    sf = R.write_state(tmp_path / f"state{seed}.npz",
                       emu.prefill(R.prompt_tokens(seed, emu.cfg.VOCAB)))
    out = tmp_path / f"run{seed}"
    S.write_run(images, emu.cfg, 8, m, sf, steps, out, defects=defects)
    return out


def _first_fail(out):
    b = [x for x in out.doc["blocks"] if x["verdict"] == "fail"]
    return (b[0]["step"], b[0]["layer"], b[0]["failed"]) if b else None


SEEN = {"k_new", "v_new", "sv_new", "q_codes", "attn_in_z", "o_in_z", "o_in_codes",
        "mlp_in_z", "mlp_in_codes", "down_in_z", "down_in_codes"}


def test_padding_rows_exist(toyd):
    _, emu, _, _ = toyd
    cfg = emu.cfg
    padded = {n: cfg.padded(r) - r for n, r, _, _ in cfg.matrices()}
    assert padded == {"qkv": 0, "o": 1, "gu": 1, "down": 1}
    assert cfg.padded(cfg.VOCAB) - cfg.VOCAB == 1 and cfg.HEAD_DIM == 64


def test_clean_run_passes_exactly(toyd, tmp_path):
    m, emu, images, _ = toyd
    out = check.check_run(m, _run(m, emu, images, tmp_path))
    mt = out.doc["metrics"]
    assert out.verdict == "PASS", out.lines
    assert mt["blocks_exact"] == mt["blocks_checked"] and mt["controls_caught"] == 5


@pytest.mark.parametrize("bits", [30, 34])
def test_block_accumulator_narrower_than_the_run_needs_fails(toyd, tmp_path, bits):
    """The review's planted defect (block accumulators wrapped, the head exact) passed at
    toy-B at 30 bits; at toy-D's stress rows it fails at the first block."""
    m, emu, images, _ = toyd
    d = S.Defects(acc_bits=bits, acc_head=False)
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=d), controls="none")
    ff = _first_fail(out)
    assert ff is not None and ff[:2] == (0, 0) and ff[2] in SEEN, out.lines


def test_head_accumulator_30_bits_fails(toyd, tmp_path):
    m, emu, images, _ = toyd
    out = check.check_run(m, _run(m, emu, images, tmp_path,
                                  defects=S.Defects(acc_bits=30)), controls="none")
    assert not out.ok


def test_accumulator_48_bits_passes(toyd, tmp_path):
    m, emu, images, _ = toyd
    out = check.check_run(m, _run(m, emu, images, tmp_path, steps=2,
                                  defects=S.Defects(acc_bits=48)), controls="none")
    assert out.ok and out.doc["metrics"]["blocks_failed"] == 0


@pytest.mark.parametrize("defect, where", [
    (S.Defects(pad_leak=(2, 1)), (2, 1)),
    (S.Defects(signmag_values=True), (0, 0)),
    (S.Defects(sv_beat_not_held=True), (0, 0)),
])
def test_layout_defects_fail_where_planted(toyd, tmp_path, defect, where):
    m, emu, images, _ = toyd
    out = check.check_run(m, _run(m, emu, images, tmp_path, defects=defect), controls="none")
    ff = _first_fail(out)
    assert ff is not None and ff[:2] == where and ff[2] in SEEN, out.lines


def test_unheld_sv_beat_changes_the_guarded_prompt(toyd, tmp_path):
    m, emu, images, _ = toyd
    out = check.check_run(m, _run(m, emu, images, tmp_path,
                                  defects=S.Defects(sv_beat_not_held=True)), controls="none")
    assert out.doc["metrics"]["guard_bytes_changed"] > 0


def test_nonzero_padding_row_is_refused(toyd):
    _, emu, images, index = toyd
    port, off = index[("o", 0, 512)]
    buf = bytearray(images[f"w_port{port}"])
    buf[off + 32 + 32] = 0x11                       # a code byte of the padding row
    with pytest.raises(RuntimeError, match="padding row"):
        S.StandIn({**images, f"w_port{port}": bytes(buf)}, emu.cfg)
