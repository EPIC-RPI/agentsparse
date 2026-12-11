"""Render the command table (`model/seq_table.py`) as `hw/seq/gen/seq_table.h` for the HLS
task `dk_seq`: one block per configuration, chosen by ``KCFG`` of `model/config.py`
(0 toy-B, 1 toy-D, 2 l1b). Generated, committed, never edited by hand;
`model/test_gen_seq_table.py` fails when the committed file is not this script's output.

    python model/gen_seq_table.py            # rewrite hw/seq/gen/seq_table.h
    python model/gen_seq_table.py --check    # exit 1 when it differs
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for p in (_HERE, _HERE.parent, _HERE.parent / "kernel" / "model"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import dk_seq as S  # noqa: E402
import seq_table as T  # noqa: E402

# this tree (hw/seq/gen), or the study shape of sim/study_view.py (hw/seq/gen)
OUT = next((d / "seq_table.h" for d in (_HERE.parents[1] / "hw" / "seq" / "gen",
                                       _HERE.parent / "hw" / "hls" / "gen") if d.is_dir()),
           _HERE.parents[1] / "hw" / "seq" / "gen" / "seq_table.h")
KCFGS = [("toy-B", {}), ("toy-D", {}), ("l1b", {}), ("toy-D1", {})]   # toy-D1: toy-D, E = 1
KMAX = 64  # tokens a done port may send for one command or at END (kv_mem: 5 N_KV, 40 at l1b)


def arr(ctype: str, name: str, vals: list[int], n: str) -> str:
    body = ", ".join(str(int(v)) for v in vals)
    return f"static const {ctype} {name}[{n}] = {{{body}}};"


def runs(ix: list[int]) -> list[tuple[int, int]]:
    """Ascending indices as [first, last] runs."""
    out: list[list[int]] = []
    for i in ix:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b) for a, b in out]


def block(cfg) -> list[str]:
    units = T.units(cfg)
    cmd_units = [u for u in units if u.commanded]
    done_units = [u for u in units if u.done]
    dport = {u.name: i for i, u in enumerate(done_units)}
    cport = {u.name: i for i, u in enumerate(cmd_units)}
    rng = T.ranges(cfg)
    sw = T.stat_words(cfg)
    ph_names = ["EMBED", "ATTN", "OPROJ", "MLP", "DOWN", "HEAD"]
    rows, first, last = [], [], []
    for ph in ph_names:
        first.append(len(rows))
        rows += T.phases(cfg)[ph]
        last.append(len(rows))
    out = [f"// configuration {cfg.name}: L {cfg.L}, P {cfg.P}, N_KV {cfg.N_KV}, E {cfg.E}",
           f"#define SQ_L {cfg.L}", f"#define SQ_P {cfg.P}", f"#define SQ_N_KV {cfg.N_KV}",
           f"#define SQ_E {cfg.E}", f"#define SQ_VOCAB {cfg.VOCAB}",
           f"#define SQ_MAX_POS {cfg.MAX_POS}",
           f"#define SQ_LAYER_BEATS {cfg.port_beats()['layer']}",
           f"#define SQ_N_CMD {len(cmd_units)}", f"#define SQ_N_DONE {len(done_units)}",
           f"#define SQ_N_ROWS {len(rows)}", f"#define SQ_N_WORDS {sw['n_words']}",
           f"#define SQ_W_PRB {sw['probe_bytes']}",
           "// the clock words (K_seq_clk): the call's cycles, six per phase kind, one per done port",
           f"#define SQ_W_CLK {sw['clk_cycles']}", f"#define SQ_W_CLKPH {sw['clk_phase']}",
           f"#define SQ_W_BUSY {sw['busy']}",
           "// the stat words that measure time (seq_table.TIMING_WORDS): no golden value",
           "#define SQ_TIMING_WORD(i) (" + " || ".join(
               f"((i) >= {a} && (i) <= {b})" for a, b in runs(T.timing_words(cfg))) + ")",
           f"#define SQ_DP_ARGMAX {dport['d_argmax']}",
           f"#define SQ_CP_QKV {cport['d_qkv']}", f"#define SQ_CP_ANORM {cport['d_anorm']}",
           f"#define SQ_DP_QKV {dport['d_qkv']}", f"#define SQ_DP_ANORM {dport['d_anorm']}",
           f"#define SQ_OP_DRAIN {T.OPC[('d_qkv', 'DRAIN')]}",
           f"#define SQ_FRAMES_PER_STEP {cfg.L * cfg.N_KV // cfg.E}",
           "// the most steps of a call at probe level 0, 1, 2 (the kernel's "
           "dk_pack.probed_steps_max)",
           arr("uint32_t", "SQ_STEPS_MAX", S.probed_steps_max(cfg), "3"),
           "// command port -> its done port (0xFF: none, w_rd)",
           arr("uint8_t", "SQ_CP_DONE", [dport.get(u.name, 0xFF) if u.done else 0xFF
                                         for u in cmd_units], "SQ_N_CMD"),
           "// done ports: unit id, tokens a command, instances merged, tokens at END,",
           "// stat word of a counter (base + layer * lstride + inst; base 0: no counter)",
           arr("uint8_t", "SQ_DP_UID", [u.uid for u in done_units], "SQ_N_DONE"),
           arr("uint8_t", "SQ_DP_NTOK", [T.expr(cfg, u.ntok) for u in done_units], "SQ_N_DONE"),
           arr("uint8_t", "SQ_DP_MERGED", [T.expr(cfg, u.merged) for u in done_units],
               "SQ_N_DONE"),
           arr("uint8_t", "SQ_DP_ENDTOK", [T.expr(cfg, u.end_tok) for u in done_units],
               "SQ_N_DONE"),
           "// done ports whose unit has DRAIN (its answer, phase 15, before its END token)",
           arr("uint8_t", "SQ_DP_DRAIN", [1 if (u.name, "DRAIN") in T.OPC else 0
                                          for u in done_units], "SQ_N_DONE"),
           arr("uint16_t", "SQ_DP_ENDBASE", [int(u.end_base) for u in done_units],
               "SQ_N_DONE"),
           arr("uint16_t", "SQ_DP_ENDLS", [int(u.end_lstride) for u in done_units],
               "SQ_N_DONE"),
           "// phases EMBED ATTN OPROJ MLP DOWN HEAD: rows [first, last)",
           arr("uint8_t", "SQ_PH_FIRST", first, "6"), arr("uint8_t", "SQ_PH_LAST", last, "6"),
           "// rows: " + "; ".join(f"{i} {c.unit} {c.op}" for i, c in enumerate(rows)),
           arr("uint8_t", "SQ_R_PORT", [cport[c.unit] for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_DP", [dport.get(c.unit, 0xFF) for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_OP", [T.OPC[(c.unit, c.op)] for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_A0K", [c.a0[0] for c in rows], "SQ_N_ROWS"),
           arr("uint32_t", "SQ_R_A0V", [c.a0[1] for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_A1K", [c.a1[0] for c in rows], "SQ_N_ROWS"),
           arr("uint32_t", "SQ_R_A1V", [c.a1[1] for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_WHEN", [c.when for c in rows], "SQ_N_ROWS"),
           arr("uint8_t", "SQ_R_PFLAG", [c.pflag for c in rows], "SQ_N_ROWS")]
    # The range check of every argument (seq_table.ranges). A constant argument is checked
    # here, once (its bit SQ_R_OKC: bit 0 arg0, bit 1 arg1); an argument that varies with
    # the call (layer, gain row, weight base, position, token) is checked by dk_seq at run
    # time against [min, max], a multiple of a power of two (mask) and, for arg1, a power
    # of two when asked. No divider in the hardware: a varying argument's multiple must be
    # a power of two, which the generator asserts.
    okc, lo0, hi0, mk0, lo1, hi1, mk1, p21 = [], [], [], [], [], [], [], []
    for c in rows:
        r = rng[(c.unit, c.op)]
        bits = 0
        for i, (a, key) in enumerate(((c.a0, "a0"), (c.a1, "a1"))):
            if a[0] == T.K_CONST:
                v = a[1]
                ok = (r[f"{key}_min"] <= v <= r[f"{key}_max"] and v % r[f"{key}_mult"] == 0
                      and (key == "a0" or not r["a1_pow2"] or (v & (v - 1)) == 0))
                if not ok:
                    raise SystemExit(f"table defect: {c.unit} {c.op} {key} = {v} is outside "
                                     f"its range {r}")
                bits |= 1 << i
            else:
                m = r[f"{key}_mult"]
                assert m & (m - 1) == 0, f"{c.unit} {c.op}: varying {key} needs a power-of-two multiple"
        okc.append(bits)
        lo0.append(r["a0_min"]), hi0.append(r["a0_max"]), mk0.append(r["a0_mult"] - 1)
        lo1.append(r["a1_min"]), hi1.append(r["a1_max"]), mk1.append(r["a1_mult"] - 1)
        p21.append(r["a1_pow2"])
    # Per phase kind, probe level and done port: the rows whose tokens that port sends, in
    # order (the k-th command a port answers in a phase is its k-th enabled row there);
    # per done port and token index: the inst a token must carry (k mod merged) and, at
    # END, the stat word of a counter (0xFFFF: no counter). These replace run-time queues,
    # divisions and multiplies in dk_seq's loops.
    qd = 8
    prows = []
    for ph in range(6):
        for lvl in range(3):
            for dp_name in [u.name for u in done_units]:
                rr = [i for i in range(first[ph], last[ph])
                      if rows[i].unit == dp_name and rows[i].when <= lvl]
                assert len(rr) <= qd, f"{dp_name}: {len(rr)} commands in one phase"
                prows += rr + [0xFF] * (qd - len(rr))
    exp_inst = []
    for u in done_units:
        mg = T.expr(cfg, u.merged)
        assert mg & (mg - 1) == 0
        for k in range(KMAX):
            exp_inst.append(k % mg)
    assert max(T.expr(cfg, u.end_tok) for u in done_units) <= KMAX
    out += [f"#define SQ_QD {qd}", f"#define SQ_KMAX {KMAX}",
            arr("uint8_t", "SQ_PROWS", prows, f"6 * 3 * SQ_N_DONE * SQ_QD"),
            arr("uint8_t", "SQ_EXP_INST", exp_inst, "SQ_N_DONE * SQ_KMAX")]
    out += [arr("uint8_t", "SQ_R_OKC", okc, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_LO0", lo0, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_HI0", hi0, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_MK0", mk0, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_LO1", lo1, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_HI1", hi1, "SQ_N_ROWS"),
            arr("uint32_t", "SQ_R_MK1", mk1, "SQ_N_ROWS"),
            arr("uint8_t", "SQ_R_P21", p21, "SQ_N_ROWS")]
    return out


def render() -> str:
    lines = ["// GENERATED by model/gen_seq_table.py from model/seq_table.py. Do not edit by hand.",
             "// The command table of dk_seq (kernel contract 2.3, 3.2, 3.9) at the configuration",
             "// KCFG selects (model/config.py): 0 toy-B, 1 toy-D, 2 l1b, 3 toy-D with E = 1.",
             "#ifndef SEQ_TABLE_H", "#define SEQ_TABLE_H", "#include <stdint.h>",
             '#include "params.h"', "",
             f"#define SQ_K_CONST {T.K_CONST}", f"#define SQ_K_LAYER {T.K_LAYER}",
             f"#define SQ_K_GAIN {T.K_GAIN}", f"#define SQ_K_WBASE {T.K_WBASE}",
             f"#define SQ_K_POS {T.K_POS}", f"#define SQ_K_TOKEN {T.K_TOKEN}",
             f"#define SQ_K_HQF {T.K_HQF}",
             f"#define SQ_STAT_MAGIC 0x{T.STAT_MAGIC:016x}ULL", ""]
    for i, (name, over) in enumerate(KCFGS):
        lines.append(("#if" if i == 0 else "#elif") + f" KCFG == {i}")
        lines += block(S.config(name, **over))
    lines += ["#else", '#error "KCFG: 0 toy-B, 1 toy-D, 2 l1b, 3 toy-D with E = 1"', "#endif", "#endif", ""]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    text = render()
    if "--check" in argv:
        same = OUT.is_file() and OUT.read_text() == text
        print("seq_table.h " + ("up to date" if same else "DIFFERS from model/seq_table.py"))
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
