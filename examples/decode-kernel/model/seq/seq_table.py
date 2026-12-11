"""The decode kernel's command table: the one source of what `dk_seq` issues (kernel
contract `kernel/contract` = decode-kernel/contract.md at the pinned commit,
sections 2.3 and 3.2, op order 1.1).

Everything the sequencer knows about the kernel's units is data here: the unit ids and
opcodes (3.2), which units take commands and answer done tokens, how many tokens a
command and END give back, the counters END carries and where they go in `stat` (3.9),
the range of every count a unit accepts, and the phases with their commands in the
order written. The Python reference sequencer (`model/dk_seq.py`) and the HLS task
(`hw/seq/dk_seq.h`, through the generated `hw/seq/gen/seq_table.h`) read the same table,
so adding an op is a table change: one ``Unit`` (if it is a new unit) and one ``Cmd`` row
in its phase. ``HAD`` shows how (the kernel revision in flight: ``d_had HAD`` between
``d_swiglu`` and the ``down_in`` quantiser), gated by the configuration's ``HAD`` key.

Each argument is a ``(kind, value)`` pair evaluated per (step, layer) by
:func:`arg_value`; the kinds are the only arithmetic the sequencer does:

- ``K_CONST v``: the constant ``v`` (a configuration value folded in at generation);
- ``K_LAYER v``: ``v + l`` (``v`` 0: the layer; the head phase's layer is ``L``);
- ``K_GAIN v``: the gain row ``2 l + v`` (``l = L`` in HEAD gives ``2 L`` with ``v = 0``);
- ``K_WBASE v``: the weight-stream base beat ``v + l * LAYER_BEATS`` (contract 3.6);
- ``K_POS``: the position ``pos0 + s``;
- ``K_TOKEN``: the step's input token (``tok0`` at ``s = 0``, then the previous step's
  argmax while the call's status is 0, else 0: the refusal rule of ``dk_seq.py``);
- ``K_HQF v``: ``v | F_l << 8`` with ``F_l`` byte ``l mod 4`` of the scalar ``hq_f[l div 4]``
  (HADQ: the site-3 QUANT's per-layer shift, kernel `dk_pack.hq_quant_arg0`).

``when`` gates a row: ``W_ALWAYS``, ``W_P1`` (probe level at least 1), ``W_P2`` (level 2).
``pflag`` sets the command's ``PROBE`` flag at that level (``0`` never): the producer of a
probe stream writes it only then (C25), and the ``d_probe`` row that drains it has the same
``when``.
"""

from __future__ import annotations

from dataclasses import dataclass

# .. the command word (contract 3.2, S1) and the done token (S2) ........................
OP_END = 0xFF
PH = {"EMBED": 0, "ATTN": 1, "OPROJ": 2, "MLP": 3, "DOWN": 4, "HEAD": 5, "END": 15}
FLAG_PROBE, FLAG_A4, FLAG_SPARSE, FLAG_FORCED = 1, 2, 4, 8
# PROPOSED (waiting on the kernel study's revised 3.9): bit 4 of the flags marks a
# command VOID, issued after the call's first refusal (policy 1 of dk_seq.policy_flags)
FLAG_VOID = 16
MODE_SPARSE, MODE_A4, MODE_FORCED = 1, 2, 4

K_CONST, K_LAYER, K_GAIN, K_WBASE, K_POS, K_TOKEN, K_HQF = range(7)


def hadq(cfg) -> bool:
    """HADQ (the kernel's dk_config, 2026-11-28): d_quant is dk-elem's d_hadq, site 3 reads
    S7 itself and takes its layer's F in arg0; no d_had."""
    return bool(cfg.p.get("HAD")) and bool(cfg.p.get("HADQ"))
W_ALWAYS, W_P1, W_P2 = 0, 1, 2

# status codes (contract 3.9)
ST_OK, ST_SCALARS, ST_LIN, ST_NONFINITE, ST_ORDER, ST_KVW, ST_ENGINE = 0, 1, 2, 3, 4, 5, 6
ST_REFUSED, ST_FRAME, ST_KVREAD = 7, 8, 9

STAT_MAGIC = 0x444B5354_00000001


@dataclass(frozen=True)
class Unit:
    """One done port of `dk_seq` and, if ``commanded``, one command port.

    ``uid``: the contract's unit id (3.2's ``unit`` field); ``ntok``: done tokens per
    command (instances behind a ``done_mrg``: one each, ``inst`` stamped); ``inst``:
    instances behind a ``cmd_fan`` (one command word reaches each); ``end_tok``: tokens at
    END; ``end_base``, ``end_lstride``: the `stat` word of a counter token is ``end_base +
    layer * end_lstride + inst`` (``end_base`` 0: no counter, the one token's value must be
    the number of commands the unit ran); ``done``: whether the unit answers at all
    (``w_rd`` does not: ``lin4 RUN``'s token covers it)."""

    name: str
    uid: int
    commanded: bool = True
    done: bool = True
    inst: str = "1"           # a configuration expression: "1", "P", "N_KV", "E"
    merged: str = "1"         # instances behind a done_mrg (token t carries inst t % merged)
    ntok: str = "1"
    end_tok: str = "1"
    end_base: str = "0"
    end_lstride: str = "0"


def units(cfg) -> list[Unit]:
    """The units in port order (command ports: the commanded ones in this order; done ports:
    those with ``done``). Stat layout (3.9): words 11 .. 11 + P - 1 reserved, written 0 (were
    beats per weight port: `lin4` answers one END token, kernel edc092d);
    then ``N_KV`` words each of kv_mem's five counters, kv_app's append bursts,
    attn_rmux's three counters (``E`` used); then probe bytes, eos, mode, probe, n_steps,
    pos0."""
    P, KV = cfg.P, cfg.N_KV
    # kernel contract 3.9 at b53781a: N_KV words each of kv_mem's five counters (counter c
    # of port j at w_kvm + c N_KV + j), kv_app's append bursts, attn_rmux's three counters
    # (counter c of engine e at w_rmx + c N_KV + e, E words of each used)
    w_kvm = 11 + P
    w_app, w_rmx = w_kvm + 5 * KV, w_kvm + 6 * KV
    w_prb = w_kvm + 9 * KV
    out = [
        Unit("d_embed", 1),
        Unit("d_state", 2),
        Unit("d_norm", 3),
        Unit("d_quant", 4),
        Unit("lin4", 5),   # one END token, its value the commands run (kernel edc092d)
        Unit("w_rd", 6, done=False, inst="P", ntok="0", end_tok="0"),
        Unit("d_rscale", 7),
        Unit("d_rope", 8),
        Unit("d_qkv", 9),
        Unit("kv_app", 10, inst="N_KV", merged="N_KV", ntok="N_KV", end_tok="N_KV",
             end_base=str(w_app)),
        Unit("d_anorm", 14),
        Unit("d_swiglu", 15),
        Unit("d_argmax", 16),
        # The small-buffer clients in their masters' client order (kernel contract 3.10:
        # sb_rw's client 0 r_rd, 1 d_probe; sb_rd's 0 e_rd, 1 g_rd, 2 t_rd): dk_top hands
        # each task the next element of a stream array, so the order of the units here is
        # the order of the clients on S41 to S44 as well as of the command and done ports
        # (hw/tapa/gen_dk_top.py). Was: d_probe, g_rd, r_rd, d_had, e_rd, t_rd.
        Unit("r_rd", 19),
        Unit("d_probe", 17, end_base=str(w_prb)),
        # the embedding reader and the kvtab reader (memory tasks, dk-mem): commanded,
        # one token a command (the kernel's dk_graph at 455e468; ids 21, 22 there)
        Unit("e_rd", 21),
        Unit("g_rd", 18),
        Unit("t_rd", 22),
    ]
    if cfg.p.get("HAD") and not hadq(cfg):
        out.append(Unit("d_had", 20))   # contract 2.3 at da113ec (A2)
    out += [
        Unit("attn_rmux", 13, commanded=False, merged="E", ntok="0", end_tok="3*E",
             end_base=str(w_rmx), end_lstride=str(KV)),
        Unit("kv_mem", 11, commanded=False, merged="N_KV", ntok="0", end_tok="5*N_KV",
             end_base=str(w_kvm), end_lstride=str(KV)),
    ]
    return out


def stat_words(cfg) -> dict[str, int]:
    """Named `stat` words (3.9) at ``cfg``. Words 4 to 10 (``cycles``, ``phase_cycles``)
    count the sequencer's loop trips (about 2 cycles each: its phase loop runs at II 2),
    not clock cycles. After ``pos0`` the clock words of a later step (kernel contract 3.9 at
    branch ``clk``), from the free-running counter `K_seq_clk` beside `dk_seq`:
    ``clk_cycles`` (the call, its start to its last END token), ``clk_phase`` (six
    words: cycles per phase kind EMBED, ATTN, OPROJ, MLP, DOWN, HEAD, summed over layers and
    steps; a phase runs from the previous phase's end, the call's first from the end of the
    scalar checks and validation) and ``busy`` (one word per done port, in done-port order: the cycles during
    which that port had a command outstanding, from its issue to the token that left the
    port idle). Widths (area): ``clk_cycles`` 48 bits, the per-phase and busy
    totals 40 bits (they wrap after 2^40 cycles, about an hour at 300 MHz)."""
    P, KV = cfg.P, cfg.N_KV
    prb = 11 + P + 9 * KV
    clk = prb + 6
    n_done = sum(u.done for u in units(cfg))
    return {"magic": 0, "status": 1, "steps_done": 2, "progress": 3, "cycles": 4,
            "phase_cycles": 5, "probe_bytes": prb, "eos": prb + 1, "mode": prb + 2,
            "probe": prb + 3, "n_steps": prb + 4, "pos0": prb + 5,
            "clk_cycles": clk, "clk_phase": clk + 1, "busy": clk + 7,
            "n_words": clk + 7 + n_done}


#: The stat words that measure time, with their word counts ("N_DONE": one a done port).
#: No model can know them: the reference sequencer writes 0 there and every comparison of
#: stat words skips exactly these (``timing_words``).
TIMING_WORDS = {"cycles": 1, "phase_cycles": 6, "clk_cycles": 1, "clk_phase": 6,
                "busy": "N_DONE"}


def timing_words(cfg) -> list[int]:
    """The indices of ``TIMING_WORDS`` at ``cfg``, ascending."""
    sw = stat_words(cfg)
    n_done = sum(u.done for u in units(cfg))
    out = []
    for k, n in TIMING_WORDS.items():
        out += range(sw[k], sw[k] + (n_done if n == "N_DONE" else n))
    return sorted(out)


# opcodes (3.2)
OPC = {("d_embed", "EMBED"): 1, ("d_state", "LOAD"): 1, ("d_state", "EMIT"): 2,
       ("d_state", "ADD"): 3, ("d_norm", "NORM"): 1, ("d_quant", "QUANT"): 1,
       ("lin4", "LOADX"): 1, ("lin4", "RUN"): 2, ("w_rd", "STREAM"): 1,
       ("d_rscale", "SCALE"): 1, ("d_rope", "ROPE"): 1, ("d_qkv", "BUILD"): 1,
       ("kv_app", "APPEND"): 1, ("d_anorm", "ANORM"): 1, ("d_swiglu", "SWIGLU"): 1,
       ("d_argmax", "ARGMAX"): 1, ("d_probe", "TOKIN"): 1, ("d_probe", "BLOCK_IN"): 2,
       ("d_probe", "TAP"): 3, ("d_probe", "QCODES"): 4, ("d_probe", "TOKEN"): 5,
       ("g_rd", "ROW"): 1, ("r_rd", "ROW"): 1, ("d_had", "HAD"): 1,
       ("e_rd", "EMBED"): 1, ("t_rd", "ROW"): 1,
       # PROPOSED (the kernel's dk_graph, 3.9 as revised; opcode numbers are this study's):
       # on status 1, d_qkv feeds and d_anorm reads attn_frames stub frames per engine
       ("d_qkv", "DRAIN"): 2, ("d_anorm", "DRAIN"): 2}

SITE = {"attn_in": 0, "o_in": 1, "mlp_in": 2, "down_in": 3, "head_in": 4}
MATRIX = {"qkv": 0, "o": 1, "gu": 2, "down": 3, "head": 4}
DEST = {"qkv": 0, "res": 1, "gu": 2, "logit": 3}


@dataclass(frozen=True)
class Cmd:
    unit: str
    op: str
    a0: tuple[int, int] = (K_CONST, 0)
    a1: tuple[int, int] = (K_CONST, 0)
    when: int = W_ALWAYS
    pflag: int = 0            # PROBE flag at this probe level and above (0: never)


def C(v: int) -> tuple[int, int]:
    return (K_CONST, int(v))


def phases(cfg) -> dict[str, list[Cmd]]:
    """The commands of each phase in the order written (contract 2.3, as revised in K1;
    the op order of 1.1)."""
    D, FF, ATT, QKV, V, HD, KV = (cfg.D_MODEL, cfg.D_FF, cfg.N_HEADS * cfg.HEAD_DIM,
                                  cfg.QKV_ROWS, cfg.VOCAB, cfg.HEAD_DIM, cfg.N_KV)
    pb = cfg.port_beats()
    rows = {n: cfg.padded(r) // cfg.P for n, r, *_ in cfg.matrices()}
    rows["head"] = cfg.padded(V) // cfg.P
    off = {"qkv": 0, "o": pb["qkv"], "gu": pb["qkv"] + pb["o"],
           "down": pb["qkv"] + pb["o"] + pb["gu"]}
    head_base = cfg.L * pb["layer"]

    def stream(m: str) -> list[Cmd]:
        base = C(head_base) if m == "head" else (K_WBASE, off[m])
        return [Cmd("lin4", "RUN", C(MATRIX[m]), C(rows[m])),
                Cmd("w_rd", "STREAM", base, C(pb[m]))]

    def norm_quant(gain_off: int, site: str) -> list[Cmd]:
        return [Cmd("g_rd", "ROW", (K_GAIN, gain_off), C(D)),
                Cmd("d_norm", "NORM", (K_GAIN, gain_off), C(D)),
                Cmd("d_quant", "QUANT", C(SITE[site]), C(D), pflag=W_P2),
                Cmd("d_probe", "TAP", C(SITE[site]), C(D), when=W_P2),
                Cmd("lin4", "LOADX", C(D))]

    mlp_tail = [Cmd("d_swiglu", "SWIGLU", C(0), C(FF))]
    if cfg.p.get("HAD") and not hadq(cfg):
        mlp_tail.append(Cmd("d_had", "HAD", C(0), C(FF)))
    down = (K_HQF, SITE["down_in"]) if hadq(cfg) else C(SITE["down_in"])
    mlp_tail += [Cmd("d_quant", "QUANT", down, C(FF), pflag=W_P2),
                 Cmd("d_probe", "TAP", C(SITE["down_in"]), C(FF), when=W_P2),
                 Cmd("lin4", "LOADX", C(FF))]
    return {
        "EMBED": [Cmd("e_rd", "EMBED", (K_TOKEN, 0), C(D)),
                  Cmd("d_embed", "EMBED", (K_TOKEN, 0), C(D)),
                  Cmd("d_state", "LOAD", C(0), C(D)),
                  Cmd("d_probe", "TOKIN")],
        "ATTN": [Cmd("d_state", "EMIT", C(0), C(D), pflag=W_P1),
                 Cmd("d_probe", "BLOCK_IN", (K_LAYER, 0), C(D), when=W_P1),
                 *norm_quant(0, "attn_in"),
                 *stream("qkv"),
                 Cmd("d_rscale", "SCALE", C(DEST["qkv"]), C(QKV)),
                 Cmd("r_rd", "ROW", (K_POS, 0), C(HD)),
                 Cmd("d_rope", "ROPE", (K_POS, 0), C(QKV)),
                 Cmd("t_rd", "ROW", (K_LAYER, 0), C(KV * cfg.KVTAB_STRIDE // 32)),  # beats
                 Cmd("d_qkv", "BUILD", (K_POS, 0), C(QKV), pflag=W_P2),
                 Cmd("kv_app", "APPEND", (K_POS, 0)),
                 Cmd("d_probe", "QCODES", (K_LAYER, 0), C(KV), when=W_P2),
                 Cmd("d_anorm", "ANORM", C(0), C(KV)),
                 Cmd("d_quant", "QUANT", C(SITE["o_in"]), C(ATT), pflag=W_P2),
                 Cmd("d_probe", "TAP", C(SITE["o_in"]), C(ATT), when=W_P2),
                 Cmd("lin4", "LOADX", C(ATT))],
        "OPROJ": [*stream("o"),
                  Cmd("d_rscale", "SCALE", C(DEST["res"]), C(D)),
                  Cmd("d_state", "ADD", C(0), C(D))],
        "MLP": [Cmd("d_state", "EMIT", C(0), C(D)),
                *norm_quant(1, "mlp_in"),
                *stream("gu"),
                Cmd("d_rscale", "SCALE", C(DEST["gu"]), C(2 * FF)),
                *mlp_tail],
        "DOWN": [*stream("down"),
                 Cmd("d_rscale", "SCALE", C(DEST["res"]), C(D)),
                 Cmd("d_state", "ADD", C(0), C(D))],
        "HEAD": [Cmd("d_state", "EMIT", C(0), C(D), pflag=W_P1),
                 Cmd("d_probe", "BLOCK_IN", (K_LAYER, 0), C(D), when=W_P1),
                 *norm_quant(0, "head_in"),
                 *stream("head"),
                 Cmd("d_rscale", "SCALE", C(DEST["logit"]), C(V)),
                 Cmd("d_argmax", "ARGMAX", C(0), C(V)),
                 Cmd("d_probe", "TOKEN")],
    }


#: the per-call phase sequence of one step: EMBED, four phases a layer, HEAD (C14)
LAYER_PHASES = ("ATTN", "OPROJ", "MLP", "DOWN")


def step_phases(cfg) -> list[tuple[str, int]]:
    """``(phase, layer)`` of one step in order; EMBED's layer is 0, HEAD's is ``L``."""
    out = [("EMBED", 0)]
    for ly in range(cfg.L):
        out += [(ph, ly) for ph in LAYER_PHASES]
    return out + [("HEAD", cfg.L)]


def ranges(cfg) -> dict[tuple[str, str], dict[str, int]]:
    """The counts each unit accepts per opcode (the sequencer checks every command against
    these before it issues it: contract 3.9, "the sequencer validates every count"). Where
    a unit is built, its own accept function is the source (`dk-elem` at 591b23f:
    ``state_ok``, ``norm_ok``, ``quant_ok``, ``rscale_ok``, ``rope_ok``, ``swiglu_ok``,
    ``argmax_ok``; `dk-mem` at 0665dfa: ``w_rd_ok``), with the build bounds at this
    configuration; elsewhere the contract's text. Keys: ``a0_max``; ``a1_min``,
    ``a1_max``, ``a1_mult`` (a multiple of), ``a1_pow2`` (1: a power of two)."""
    D, FF, V, HD, KV = cfg.D_MODEL, cfg.D_FF, cfg.VOCAB, cfg.HEAD_DIM, cfg.N_KV
    big = (1 << 24)
    span = (1 << 32) - 1
    grp = (cfg.G_Q + 2) * HD
    r = {
        ("d_embed", "EMBED"): dict(a0_max=V - 1, a1_min=D, a1_max=D),
        ("d_state", "LOAD"): dict(a1_min=16, a1_max=D, a1_mult=16),
        ("d_state", "EMIT"): dict(a1_min=16, a1_max=D, a1_mult=16),
        ("d_state", "ADD"): dict(a1_min=16, a1_max=D, a1_mult=16),
        ("d_norm", "NORM"): dict(a0_max=2 * cfg.L, a1_min=16, a1_max=D, a1_pow2=1),
        # HADQ: site 3's arg0 carries F in bits 15:8 (any signed byte)
        ("d_quant", "QUANT"): dict(a0_max=0xFF03 if hadq(cfg) else 4, a1_min=64,
                                   a1_max=max(D, FF), a1_mult=64),
        ("lin4", "LOADX"): dict(a0_min=64, a0_max=FF, a0_mult=64, a1_max=0),
        ("lin4", "RUN"): dict(a0_max=4, a1_min=1, a1_max=big),
        ("w_rd", "STREAM"): dict(a0_max=span, a1_min=1, a1_max=span),
        ("d_rscale", "SCALE"): dict(a0_max=3, a1_min=1, a1_max=big),
        ("d_rope", "ROPE"): dict(a0_max=cfg.MAX_POS - 1, a1_min=grp, a1_max=big, a1_mult=grp),
        ("d_qkv", "BUILD"): dict(a0_max=cfg.MAX_POS - 1, a1_min=cfg.QKV_ROWS,
                                 a1_max=cfg.QKV_ROWS),
        ("kv_app", "APPEND"): dict(a0_max=cfg.MAX_POS - 1, a1_max=0),
        ("d_anorm", "ANORM"): dict(a0_max=0, a1_min=KV, a1_max=KV),
        ("d_swiglu", "SWIGLU"): dict(a0_max=0, a1_min=64, a1_max=big, a1_mult=64),
        ("d_argmax", "ARGMAX"): dict(a0_max=0, a1_min=2, a1_max=big),
        ("d_probe", "TOKIN"): dict(a0_max=0, a1_max=0),
        ("d_probe", "BLOCK_IN"): dict(a0_max=cfg.L, a1_min=D, a1_max=D),
        ("d_probe", "TAP"): dict(a0_max=4, a1_min=64, a1_max=max(D, FF)),
        ("d_probe", "QCODES"): dict(a0_max=cfg.L - 1, a1_min=KV, a1_max=KV),
        ("d_probe", "TOKEN"): dict(a0_max=0, a1_max=0),
        ("g_rd", "ROW"): dict(a0_max=2 * cfg.L, a1_min=D, a1_max=D),
        ("r_rd", "ROW"): dict(a0_max=cfg.MAX_POS - 1, a1_min=HD, a1_max=HD),
        ("d_had", "HAD"): dict(a0_max=0, a1_min=FF, a1_max=FF, a1_pow2=1),
        ("e_rd", "EMBED"): dict(a0_max=V - 1, a1_min=D, a1_max=D),
        ("t_rd", "ROW"): dict(a0_max=cfg.L - 1, a1_min=KV * cfg.KVTAB_STRIDE // 32,
                              a1_max=KV * cfg.KVTAB_STRIDE // 32),
        ("d_qkv", "DRAIN"): dict(a1_min=0, a1_max=(1 << 32) - 1),
        ("d_anorm", "DRAIN"): dict(a1_min=0, a1_max=(1 << 32) - 1),
    }
    for v in r.values():
        v.setdefault("a0_min", 0)
        v.setdefault("a0_mult", 1)
        v.setdefault("a0_max", 0)
        v.setdefault("a1_min", 0)
        v.setdefault("a1_mult", 1)
        v.setdefault("a1_pow2", 0)
    return r


def expr(cfg, s: str) -> int:
    """A ``Unit`` count expression at ``cfg`` (``"P"``, ``"2*N_KV"``, a literal)."""
    env = {"P": cfg.P, "N_KV": cfg.N_KV, "E": cfg.E}
    return int(eval(s, {"__builtins__": {}}, env))  # noqa: S307 (table literals only)


__all__ = ["C", "Cmd", "DEST", "FLAG_A4", "FLAG_FORCED", "FLAG_PROBE", "FLAG_SPARSE", "K_CONST",
           "K_GAIN", "K_HQF", "K_LAYER", "K_POS", "K_TOKEN", "K_WBASE", "LAYER_PHASES", "MATRIX",
           "OPC", "OP_END", "PH", "SITE", "STAT_MAGIC", "TIMING_WORDS", "Unit", "W_ALWAYS",
           "W_P1", "W_P2", "expr", "phases", "ranges", "stat_words", "step_phases",
           "timing_words", "units"]
