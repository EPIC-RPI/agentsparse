"""The command order against the emulator (part 3): the reference sequencer's
commands, executed unit by unit on the contract's streams with the emulator's own ops
(`model/dk_cmdsim.py`), reproduce the emulator's forward pass bit for bit at toy-A, toy-B
(8- and 4-bit activations) and toy-D, in free-running and forced calls, at every probe
level; and planted defects of the command table (the negative controls) do not."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

import dk_cmdsim as K
import dk_run
import dk_seq as S
import seq_table as T
from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system.emulator import load_class

from pathlib import Path

# the kernel manifests: model/systems/ in this tree, kernel/ in the study shape (sim/study_view.py)
KERNEL = next(d for d in (Path(__file__).resolve().parents[1] / "systems",
                          Path(__file__).resolve().parents[1] / "kernel") if d.is_dir())
CONFIGS = {"toy-A": "system.toml", "toy-B": "system_toyB.toml",
           "toy-B-a4": "system_toyB_a4.toml", "toy-D": "system_toyD.toml",
           "toy-D-unit": "system_toyD_unit.toml"}   # DkEmulatorUnit: the unit's attention


@lru_cache(maxsize=None)
def emu_of(key):
    m = mf.load(KERNEL / CONFIGS[key])
    cls, _, _ = load_class(m.emulator, m.root)
    return cls(m)


def setup(key, seed=1, steps=3, probe=2, mode=0):
    emu = emu_of(key)
    cfg = S.config(key.replace("-a4", "").replace("-unit", ""))
    st = emu.prefill(dk_run.prompt_tokens(seed, cfg.VOCAB))
    if getattr(emu, "bits", 8) == 4:
        mode |= T.MODE_A4
    sc = S.Scalars(steps, int(st["position"]), int(st["token"]), probe=probe, mode=mode)
    return emu, cfg, st, sc


def compare(k, ref, sc, cfg):
    """Every probe the kernel's dump holds at this level equals the emulator's."""
    P = k.probes
    assert P["token"] == ref["token"]
    assert P["token_fed"] == ref["token_fed"]
    for (t, t2), (v1, v2) in P["top2"]:
        pass
    assert [p[0] for p in P["top2"]] == [r[0] for r in ref["top2"]]
    assert all(np.array_equal(np.float32(a[1]).view(np.uint32), np.float32(b[1]).view(np.uint32))
               for a, b in zip(P["top2"], ref["top2"]))
    if sc.probe >= 1:
        assert set(P["block_in"]) == set(ref["block_in"])
        for key, v in ref["block_in"].items():
            assert np.array_equal(np.asarray(P["block_in"][key]).view(np.uint32),
                                  np.asarray(v, dtype=np.float32).view(np.uint32)), key
    else:
        assert not P["block_in"]
    if sc.probe == 2:
        assert set(P["taps"]) == set(ref["taps"])
        for key, (c, z) in ref["taps"].items():
            kc, kz = P["taps"][key]
            assert np.array_equal(kc, c) and kz == z, key
        if cfg.name != "toy-A":
            assert set(P["q_codes"]) == set(ref["q_codes"])
            for key, v in ref["q_codes"].items():
                assert np.array_equal(P["q_codes"][key], v), key
    else:
        assert not P["taps"] and not P["q_codes"]
    # the K/V appends (read back from the images on the card): every head of every layer
    m = k.emu.manifest
    for ly in range(cfg.L):
        for p in m.histories():
            want = np.asarray(ref["hist"][ly][p.name])
            got = np.stack([np.stack(k.hist[ly][j][p.name]) for j in range(cfg.N_KV)],
                           axis=2 if cfg.name == "toy-A" else 1)
            assert np.array_equal(got, want), (ly, p.name)


@pytest.mark.parametrize("key", list(CONFIGS))
@pytest.mark.parametrize("probe", [0, 1, 2])
def test_free_running(key, probe):
    emu, cfg, st, sc = setup(key, seed=1 + probe, probe=probe)
    ref = K.reference(emu, st, sc)
    k = K.Kernel(emu, cfg, st)
    assert k.call(sc) is None
    compare(k, ref, sc, cfg)


def test_two_references_differ():
    """toy-D's two references are not the same function: the unit's attention (DkEmulatorUnit)
    and the dense definition P5 (DkEmulator) give different block inputs on the same call
    (the kernel study found 1.12e-06 at the first block), so a run is checked against the
    one its attention computes, never both."""
    emu_p, cfg, st, sc = setup("toy-D", seed=3, steps=3, probe=1)
    emu_u = emu_of("toy-D-unit")
    rp, ru = K.reference(emu_p, st, sc), K.reference(emu_u, st, sc)
    assert any(not np.array_equal(np.asarray(rp["block_in"][k], np.float32).view(np.uint32),
                                  np.asarray(ru["block_in"][k], np.float32).view(np.uint32))
               for k in rp["block_in"])


@pytest.mark.parametrize("key", ["toy-A", "toy-B", "toy-D", "toy-D-unit"])
def test_forced(key):
    """Forced-token mode (mode bit 2): every step's input is ``forced[s]``, step 0
    included (contract 2.1: tok0 is ignored), not the argmax."""
    emu, cfg, st, sc = setup(key, seed=4, steps=4, probe=2, mode=T.MODE_FORCED)
    rng = np.random.default_rng(9)
    forced = [int(x) for x in rng.integers(0, cfg.VOCAB, sc.n_steps)]
    ref = K.reference(emu, st, sc, forced=forced)
    k = K.Kernel(emu, cfg, st, forced=forced)
    assert k.call(sc) is None
    assert k.probes["token_fed"] == forced
    compare(k, ref, sc, cfg)


def test_more_steps_toyb():
    emu, cfg, st, sc = setup("toy-B", seed=7, steps=12, probe=1)
    ref = K.reference(emu, st, sc)
    k = K.Kernel(emu, cfg, st)
    assert k.call(sc) is None
    compare(k, ref, sc, cfg)


# .. negative controls: planted defects of the command table ..........................

def _swap_rows(ph_want, a, b):
    def f(ph, ly, s, cmds):
        if ph != ph_want:
            return cmds
        cmds = list(cmds)
        cmds[a], cmds[b] = cmds[b], cmds[a]
        return cmds
    return f


def _edit_arg(unit, op, which, delta, ph_want=None):
    def f(ph, ly, s, cmds):
        out = []
        for u, o, w in cmds:
            if u == unit and o == op and (ph_want is None or ph == ph_want):
                fl = S.cmd_fields(w)
                fl[which] += delta
                w = S.cmd_word(fl["op"], fl["phase"], fl["layer"], fl["flags"], fl["step"],
                               fl["a0"], fl["a1"])
            out.append((u, o, w))
        return out
    return f


DEFECTS = {
    # the MLP norm with the attention norm's gain row: values differ
    "gain_row": _edit_arg("g_rd", "ROW", "a0", -1, "MLP"),
    # the rotary table one position late: values differ
    "rope_pos": _edit_arg("r_rd", "ROW", "a0", 1),
    # o projection's rows routed to the qkv destination: d_rope never gets them
    "scale_dest": _edit_arg("d_rscale", "SCALE", "a0", -1, "OPROJ"),
    # the down projection read from the gu region of the weight stream: lin4 refuses (2)
    "wbase": _edit_arg("w_rd", "STREAM", "a0", -1, "DOWN"),
}


@pytest.mark.parametrize("name", list(DEFECTS))
def test_negative_control_table(name):
    emu, cfg, st, sc = setup("toy-B", seed=3, probe=2)
    ref = K.reference(emu, st, sc)
    k = K.Kernel(emu, cfg, st, table_defect=DEFECTS[name])
    try:
        first = k.call(sc)
    except (K.Deadlock, KeyError, ValueError, IndexError):
        return
    if first is not None:
        return
    with pytest.raises(AssertionError):
        compare(k, ref, sc, cfg)


def test_negative_control_order():
    """``lin4 LOADX`` of ``o_in`` written before the quantiser that feeds it in ATTN is
    harmless (lin4 waits on the stream); but the attention norm's quantiser written before
    ``d_anorm`` in a swapped table makes ``d_quant`` take a frame that is not there yet:
    still harmless in dataflow. A swap that reorders one unit's own commands is not: the
    two ``d_quant`` commands of ATTN swapped read the attention output first."""
    emu, cfg, st, sc = setup("toy-B", seed=3, probe=0)
    rows = [c for c in S.phase_cmds(cfg, sc, "ATTN", 0, 0, 0)]
    qi = [i for i, (u, _, _) in enumerate(rows) if u == "d_quant"]
    k = K.Kernel(emu, cfg, st, table_defect=_swap_rows("ATTN", qi[0], qi[1]))
    with pytest.raises((K.Deadlock, AssertionError)):
        k.call(sc)
        compare(k, K.reference(emu, st, sc), sc, cfg)


# .. the refusal rule ...................................................................

def test_refusal_runs_to_the_end():
    """d_norm refuses its third command (step 0, layer 1's ATTN): the call still issues
    every command, ends, and reports that refusal first."""
    emu, cfg, st, sc = setup("toy-B", seed=5, steps=3, probe=1)
    k = K.Kernel(emu, cfg, st, refuse={("d_norm", 2): T.ST_REFUSED})
    first = k.call(sc)
    assert first == (T.ST_REFUSED, 3, 1, T.PH["ATTN"], 0)
    assert k.frames_seen == [sc.filled(cfg).attn_frames]
    assert len(k.probes["token"]) == sc.n_steps


def test_stop_rule_hangs():
    """The contract's text (3.9: "start no further phase, send END") on the same refusal:
    the engine, invoked once with ``cfg_frames = attn_frames`` (C13), never gets its
    remaining frames, so its end-of-call word and the END tokens of attn_rmux and kv_mem
    never come."""
    emu, cfg, st, sc = setup("toy-B", seed=5, steps=3, probe=1)
    k = K.Kernel(emu, cfg, st, refuse={("d_norm", 2): T.ST_REFUSED}, rule="stop")
    with pytest.raises(K.Deadlock, match="end-of-call word never comes"):
        k.call(sc)
