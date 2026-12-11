"""Golden vectors for dk_seq's C testbench (tb/hls/tb_dk_seq.cpp), written from the reference
sequencer (`model/dk_seq.py`) at the point's KCFG and POLICY.

`asp regress` runs `python model/gen_vectors.py --out DIR` with the point's parameters in
the environment. One case per directory, each a whole kernel call: the done bus, every
token the units send in the order they answer (``done_bus.bin``: per token four
little-endian uint32 of the 128-bit word, then its done port), the command bus dk_seq must
write, in order (``cmd_bus.bin``, the same layout with the command port), and the stat
stream (``stat.bin``: value low, value high, word index, last); ``meta.json`` holds the
scalars and the counts. The testbench feeds the done
tokens, runs one call, and compares every command word and every stat write; the stat
words that measure time (``seq_table.TIMING_WORDS``: loop trips and clock words, no golden,
written 0 here) are compared for presence only. The cases run one
after another in one process: back-to-back calls with no reset between them.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent / "kernel" / "model"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
from agentsparse.flow import vectors  # noqa: E402
from config import PARAMS  # noqa: E402

import dk_seq as S  # noqa: E402
import seq_table as T  # noqa: E402

CFG_NAMES = {0: "toy-B", 1: "toy-D", 2: "l1b"}


def words128(ws: list[int]) -> np.ndarray:
    a = np.zeros((len(ws), 4), dtype=np.uint32)
    for i, w in enumerate(ws):
        for k in range(4):
            a[i, k] = (w >> (32 * k)) & 0xFFFFFFFF
    return a.reshape(-1)


class Recording(S.Responder):
    """The stand-in units of `dk_seq.Responder`, recording what each done port sends."""

    def __init__(self, cfg, plants=()):
        super().__init__(cfg, plants)
        self.sent = {u.name: [] for u in T.units(cfg) if u.done}

    def __call__(self, unit, w):
        out = super().__call__(unit, w)
        self.sent.setdefault(unit, []).extend(out)
        return out

    def end(self, unit):
        out = super().end(unit)
        self.sent[unit].extend(out)
        return out


class BadToken(Recording):
    """The argmax of step 0 reports VOCAB (out of range)."""

    def __call__(self, unit, w):
        out = S.Responder.__call__(self, unit, w)
        if unit == "d_argmax" and S.cmd_fields(w)["step"] == 0:
            f = S.done_fields(out[0])
            out[0] = S.done_word(f["unit"], 0, f["phase"], f["layer"], self.cfg.VOCAB)
        self.sent[unit].extend(out)
        return out


EARLY_END = {"free_p1", "bad_nsteps", "end_status"}


def early_end(cfg, res) -> None:
    """The count-terminated units' END tokens (attn_rmux S34, kv_mem S35) moved early on the
    done bus, as on the card, where they end on their counts: before the last d_argmax
    token of the call (or first, when no step ran)."""
    dp = {u.name: i for i, u in enumerate([u for u in T.units(cfg) if u.done])}
    mine = {dp["attn_rmux"], dp["kv_mem"]}
    ends = [x for x in res.done_bus if x[0] in mine and S.done_fields(x[1])["phase"] == 15]
    rest = [x for x in res.done_bus if x not in ends]
    at = max([i for i, x in enumerate(rest) if x[0] == dp["d_argmax"]] or [0])
    if at == 0 and not any(x[0] == dp["d_argmax"] for x in rest):
        at = 0
    res.done_bus[:] = rest[:at] + ends + rest[at:]


def shuffle_end(cfg, res) -> None:
    """S34's and S35's END tokens in reverse input order (the last engine's and port's
    first, each input's counters reversed): done_scan gives no order across inputs and
    dk_seq places each by its own fields (a review)."""
    dp = {u.name: i for i, u in enumerate([u for u in T.units(cfg) if u.done])}
    for unit in ("attn_rmux", "kv_mem"):
        at = [i for i, x in enumerate(res.done_bus)
              if x[0] == dp[unit] and S.done_fields(x[1])["phase"] == 15]
        toks = [res.done_bus[i] for i in at][::-1]
        for i, x in zip(at, toks):
            res.done_bus[i] = x


def case(cfg, sc: S.Scalars, resp: Recording, name: str = ""):
    res = S.RefSeq(cfg, sc, policy=PARAMS["POLICY"]).run(resp, resp.end)
    if name in EARLY_END:
        early_end(cfg, res)
    if name.startswith("end_shuffle"):
        shuffle_end(cfg, res)
    sc = sc.filled(cfg)
    units = T.units(cfg)
    arrays, meta = {}, {"n_steps": sc.n_steps, "pos0": sc.pos0, "tok0": sc.tok0,
                        "mode": sc.mode, "probe": sc.probe, "eos": sc.eos,
                        "attn_frames": sc.attn_frames, "attn_dense": sc.attn_dense, "kv_cap": sc.kv_cap,
                        **{f"hq_f{i}": int(v) for i, v in enumerate(sc.hq_f)},
                        "status_lo": res.status & 0xFFFFFFFF, "status_hi": res.status >> 32}
    for name, bus in (("done_bus", res.done_bus), ("cmd_bus", res.cmd_bus)):
        a = np.zeros((len(bus), 5), dtype=np.uint32)
        for i, (port, w) in enumerate(bus):
            a[i, :4] = words128([w]).reshape(4)
            a[i, 4] = port
        arrays[name] = a.reshape(-1)
        meta[f"n_{name}"] = len(bus)
    st = np.zeros((len(res.stat), 4), dtype=np.uint32)
    for i, (idx, v) in enumerate(res.stat):
        st[i] = [v & 0xFFFFFFFF, v >> 32, idx, 1 if i == len(res.stat) - 1 else 0]
    arrays["stat"] = st.reshape(-1)
    meta["n_stat"] = len(res.stat)
    return arrays, meta, res


def cases(cfg) -> dict[str, tuple[S.Scalars, Recording]]:
    n = PARAMS["TB_STEPS"]
    pos0, tok0 = 7, 5
    out = {
        "free_p0": (S.Scalars(n, pos0, tok0, probe=0, eos=3), Recording(cfg)),
        # HADQ: every layer its own F (bytes of both signs) in the site-3 QUANT
        "free_p1": (S.Scalars(n, pos0, tok0, probe=1,
                              hq_f=(0x80FF0311, 0x7F01FD12, 0x11223344, 0xEEDDCCBB)),
                    Recording(cfg)),
        "free_p2": (S.Scalars(n + 1, pos0 + 100, cfg.VOCAB - 1, probe=2), Recording(cfg)),
        "modes": (S.Scalars(n, pos0, 0xFFFFFFFF, mode=T.MODE_A4 | T.MODE_SPARSE | T.MODE_FORCED,
                            probe=1), Recording(cfg)),
        "bad_nsteps": (S.Scalars(0, pos0, tok0), Recording(cfg)),
        "bad_frames": (S.Scalars(n, pos0, tok0, attn_frames=1), Recording(cfg)),
        "bad_kv_cap": (S.Scalars(n, pos0, tok0, kv_cap=pos0 + n - 1), Recording(cfg)),
        "bad_pos": (S.Scalars(n, cfg.MAX_POS - 1, tok0), Recording(cfg)),
        "status4": (S.Scalars(n, pos0, tok0, probe=2), Recording(cfg, [S.Plant("d_rope", 1, -1)])),
        "rmux_early": (S.Scalars(n, pos0, tok0), Recording(cfg, [S.Plant("attn_rmux_early", 6, 9)])),
        "end_status": (S.Scalars(n, pos0, tok0),
                       Recording(cfg, [S.Plant("attn_rmux", -1, T.ST_KVREAD)])),
        "bad_token": (S.Scalars(n, pos0, tok0), BadToken(cfg)),
        "end_shuffle": (S.Scalars(n, pos0, tok0, probe=1), Recording(cfg)),
        "end_shuffle_early": (S.Scalars(n, pos0, tok0),
                              Recording(cfg, [S.Plant("attn_rmux_early", 6, 9)])),
        # S5: a stray token on d_embed's port after phase 3's last (status 4, no hang)
        "stray": (S.Scalars(n, pos0, tok0, probe=2), Recording(cfg, [S.Plant("stray:d_embed", 3, 0)])),
        "stray_late": (S.Scalars(n, pos0, tok0), Recording(cfg, [S.Plant("stray:d_norm", 8, 0),
                                                                 S.Plant("d_quant", 30, 3)])),
    }
    if PARAMS["TB_PLANTS"]:
        codes = [2, 3, 5, 6, 7, 8, 9]
        for i, u in enumerate(T.units(cfg)):
            if u.commanded and u.done:
                k = 3 if u.name not in ("d_embed", "d_argmax") else 1
                out[f"plant_{u.name}"] = (S.Scalars(n, pos0, tok0, probe=2),
                                          Recording(cfg, [S.Plant(u.name, k, codes[i % 7])]))
        # two refusals in one phase: the first written is kept
        out["plant_two"] = (S.Scalars(n, pos0, tok0),
                            Recording(cfg, [S.Plant("d_quant", 2, 3), S.Plant("d_norm", 1, 8)]))
        out["plant_two_8"] = (S.Scalars(n, pos0, tok0),
                              Recording(cfg, [S.Plant("d_quant", 2, 8), S.Plant("d_norm", 1, 8)]))
    return out


def main() -> int:
    out = vectors.cli_out(__doc__)
    cfg = S.config(CFG_NAMES[PARAMS["KCFG"]])
    written = {}
    for name, (sc, resp) in cases(cfg).items():
        arrays, meta, res = case(cfg, sc, resp, name)
        written[name] = (arrays, meta)
        print(f"{name}: status 0x{res.status:x} steps_done {res.steps_done} "
              f"commands {sum(len(v) for v in res.cmds.values())}")
    vectors.write(out, written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
