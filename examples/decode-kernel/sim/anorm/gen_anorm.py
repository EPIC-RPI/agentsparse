"""Cases for d_anorm's task bench (sim/anorm/tb_anorm.cpp, run by sim/anorm/run.sh): random engine frames at a
configuration's N_KV, E, G_Q, HEAD_DIM, the expected S6 words from the kernel emulator's
`attn_norm` (model/dk_emu.py), and the error rules of the kernel contract 3.9 (a
frame that ends early or late or is a one-word stub, a stub sigma: 8; a den of 0: 6; a
non-finite product: 3; arg1 not N_KV: 7; VOID: stubs, answered 0; DRAIN; an unknown opcode: 7).

    python sim/anorm/gen_anorm.py CONFIG OUT_FILE      CONFIG: toy-B | toy-D | l1b
One text file: per case a line `case NAME status n_out`, the commands, sigmas, frames per
engine (beats as hex, 257 bits) and the expected output words (513 bits, hex).
"""
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402

import dk_emu  # noqa: E402
import dk_seq as S  # noqa: E402

f32 = np.float32


def frame_beats(acc, den):
    """One engine frame: per query HEAD_DIM int64 acc, 4 a beat, then a den beat; last on
    the final beat."""
    G, HD = acc.shape
    beats = []
    for g in range(G):
        for k in range(HD // 4):
            v = 0
            for i in range(4):
                v |= (int(acc[g, 4 * k + i]) & (2 ** 64 - 1)) << (64 * i)
            beats.append(v)
        beats.append(int(den[g]) & (2 ** 64 - 1))
    return beats


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    cfg = S.config(name)
    KV, E, G, HD, WE = cfg.N_KV, cfg.E, cfg.G_Q, cfg.HEAD_DIM, 16
    rng = np.random.default_rng([0xA11, KV, HD])
    lines = [f"cfg {KV} {E} {G} {HD}"]

    def case(nm, kind, opcode=1, arg1=None, flags=0, mutate=None, sig_stub=False, n_drain=0):
        acc = rng.integers(-2 ** 40, 2 ** 40, size=(KV, G, HD), dtype=np.int64)
        den = rng.integers(1, 2 ** 30, size=(KV, G), dtype=np.int64)
        if kind == "small":                      # small magnitudes and extremes
            acc = rng.integers(-3, 4, size=(KV, G, HD), dtype=np.int64)
            den = rng.integers(1, 5, size=(KV, G), dtype=np.int64)
            acc[0, 0, 0], acc[0, 0, 1] = 2 ** 47 - 1, -2 ** 47
        sigma = (f32(2.0) ** rng.integers(-20, -2, size=KV).astype(f32) * f32(1.37)).astype(f32)
        status = 0
        if kind == "den0":
            den[KV - 1, G - 1] = 0
            status = 6
        frames = [frame_beats(acc[j], den[j]) for j in range(KV)]
        lasts = [[i == len(fr) - 1 for i in range(len(fr))] for fr in frames]
        if kind == "short":
            frames[0], lasts[0] = frames[0][:-3], lasts[0][:-3]
            lasts[0][-1] = True
            status = 8
        if kind == "long":
            frames[KV - 1] = frames[KV - 1] + [7, 9]
            lasts[KV - 1] = [False] * (len(frames[KV - 1]) - 1) + [True]
            status = 8
        if kind == "stub":
            frames[KV // 2], lasts[KV // 2] = [2 ** 256 - 1], [True]
            status = 8
        if kind == "void":
            frames = [[2 ** 256 - 1] for _ in range(KV)]
            lasts = [[True] for _ in range(KV)]
        sig = [int(np.float32(x).view(np.uint32)) for x in sigma]
        if sig_stub:
            sig[1 % KV] = 0xFFFFFFFF
            status = 8
        a1 = KV if arg1 is None else arg1
        if a1 != KV:
            status = 7
        if opcode == 2:                          # DRAIN: n_drain stub frames an engine
            lines.append(f"case {nm} 0 0 2 {n_drain} {flags}")
            lines.append("sig")
            for e in range(E):
                lines.append(f"eng {e} " + " ".join(f"1{2 ** 256 - 1:064x}" for _ in range(n_drain)))
            return
        if opcode not in (1, 2):
            lines.append(f"case {nm} 7 0 {opcode} {a1} {flags}")
            lines.append("sig")
            for e in range(E):
                lines.append(f"eng {e}")
            return
        exp = []
        if status == 0 and not flags & 16:
            o = np.stack([dk_emu.attn_norm(acc[j], den[j], f32(sigma[j])) for j in range(KV)])
            flat = np.asarray(o, dtype=np.float32).reshape(-1).view(np.uint32)
            for wi in range(len(flat) // WE):
                v = 0
                for l in range(WE):
                    v |= int(flat[wi * WE + l]) << (32 * l)
                if wi == len(flat) // WE - 1:
                    v |= 1 << 512
                exp.append(v)
        else:
            exp = [(1 << 512) | (2 ** 512 - 1)]
        st = 0 if flags & 16 else status
        lines.append(f"case {nm} {st} {len(exp)} {opcode} {a1} {flags}")
        lines.append("sig " + " ".join(f"{x:08x}" for x in sig))
        for e in range(E):                       # frame j goes to engine j % E, in order
            bs = []
            for j in range(e, KV, E):
                bs += [f"{int(l)}{b:064x}" for b, l in zip(frames[j], lasts[j])]
            lines.append(f"eng {e} " + " ".join(bs))
        lines.append("exp " + " ".join(f"{v:0129x}" for v in exp))

    for i in range(4):
        case(f"rand{i}", "rand")
    case("small", "small")
    case("den0", "den0")
    case("short", "short")
    case("long", "long")
    case("stub", "stub")
    case("sigstub", "rand", sig_stub=True)
    case("badarg", "rand", arg1=KV + 1)
    case("void", "void", flags=16)
    case("drain", "rand", opcode=2, n_drain=3)
    case("badop", "rand", opcode=9)
    case("after", "rand")                         # a good command after the bad ones
    out.write_text("\n".join(lines) + "\n")
    print(f"{out}: {sum(1 for x in lines if x.startswith('case'))} cases at {name}")


main()
