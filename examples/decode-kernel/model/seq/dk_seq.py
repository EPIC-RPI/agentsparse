"""The reference sequencer: the golden of `dk_seq` (kernel contract 2.1, 2.3, 3.2, 3.9).

The emulator defines values, not command traces; this module derives the trace from the
contract's command table (`model/seq_table.py`) and the emulator's op order. Two parts:

- :func:`schedule` and :func:`phase_cmds`: the command words of a call, per phase, from
  the call's scalars (and the tokens fed back), with every count checked against the
  receiving unit's range (:func:`arg_ok`) before the word exists;
- :class:`RefSeq`: the sequencer itself as a function of the done tokens it receives (a
  ``respond(port, word) -> [tokens]`` callback stands for the units). It returns the words
  written on every command port, in order, the `stat` writes, and the call's status. The
  HLS task's streams are checked against these traces word for word.

**The refusal rule** (contract 3.9, "the sequencer"; decided here): on a done
token with a nonzero status, or one `dk_seq` finds out of order (status 4), the sequencer

1. records the call's first refusal: the earliest phase (in call order) with a nonzero
   token, and in it the command issued first, its first nonzero token: code, unit, layer,
   phase, step (stat word 1). Ties in time do not exist in this order, so the record is
   the same whatever order the tokens arrive in;
2. **keeps running the call to its end**: every remaining command of every remaining step
   is issued as if the status were 0, except that EMBED's token argument is 0 from the
   step after the refusal on (an undefined argmax is never fed back). A token fed back at
   or above ``VOCAB`` is the sequencer's own refusal (7, unit 0, at that step's EMBED) and
   0 is fed instead; in forced mode the argument is always 0 (the reader takes
   ``forced[s]``, contract 2.1: ``tok0`` is ignored). Every unit then moves
   the frames its commands imply (each unit's rule of 3.9) and every count-terminated task
   (the engines on ``cfg_frames = attn_frames``, C13; the memory tasks on the engines'
   end-of-call word) reaches its count, so END collects every token and the call returns;
3. ``steps_done`` is the number of steps before the refusal's step.

Why not the contract's "start no further phase, send END": the engines end on their
frame count (C13), not on a command; stopped early they never write their end-of-call
word, so `attn_rmux`'s and `kv_mem`'s END tokens never come and the call hangs (shown by
`model/dk_cmdsim.py` with ``rule="stop"``, test ``test_stop_rule_hangs``). The cost of
running on: a refused call takes as long as a good one, and its K/V appends after the
refusal hold zeros (the host discards the cache from the refusal's step).

Status 1 (the call's scalars, 2.1) is found before any command: no step runs, END is sent
to every unit at once (every task is invoked and must end) and its tokens collected.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import seq_table as T

M64 = (1 << 64) - 1


# .. configuration ..................................................................

@dataclass(frozen=True)
class SeqConfig:
    """A kernel configuration (vendored `model/dk_config.py`) with what the
    sequencer needs besides: ``E`` (attention engines: 1 at the toys, as contract 4's
    toy-B stand-in; 2 at toy-D and l1b) and, at toy-A (the fixture, which has no weight
    layout), toy-B's layout parameters for the stream lengths."""

    kc: object
    E: int

    def __getattr__(self, k):
        if k == "p":
            return self.kc.p
        return getattr(self.kc, k)

    @property
    def name(self) -> str:
        return self.kc.name


E_OF = {"toy-A": 1, "toy-B": 1, "toy-D": 2, "l1b": 2}
#: a kernel configuration built with another engine count: toy-D1 is toy-D with one engine
#: serving both K/V ports (E = 1 with N_KV = 2: the error path's other shape)
ALIAS = {"toy-D1": ("toy-D", {"E": 1})}


def config(name: str, **over) -> SeqConfig:
    import dk_config

    if name in ALIAS:
        name, base = ALIAS[name]
        over = {**base, **over}
    kc = dk_config.get(name)
    if name == "toy-A":
        b = dk_config.get("toy-B")
        p = dict(b.p)
        p.update(kc.p)
        p.pop("HAD", None)
        kc = dk_config.Config("toy-A", p)
    if over:
        p = dict(kc.p)
        p.update({k: v for k, v in over.items() if k != "E"})
        kc = dk_config.Config(kc.name, p)
    return SeqConfig(kc, int(over.get("E", E_OF[name])))


@dataclass(frozen=True)
class Scalars:
    """The call's scalar arguments (contract 2.1, arguments 0 to 7)."""

    n_steps: int
    pos0: int
    tok0: int
    mode: int = 0
    probe: int = 0
    eos: int = 0xFFFFFFFF
    attn_frames: int | None = None    # None: the right value for n_steps
    attn_dense: int | None = None     # None: 1 - mode.SPARSE
    kv_cap: int | None = None         # positions every K/V image holds; None: room for the call
    hq_f: tuple = (0, 0, 0, 0)        # HADQ: the scalars hq_f0..3 (layer l's F: byte l % 4 of
    #                                   word l // 4; kernel dk_pack.hq_f_scalars); else ignored

    def filled(self, cfg) -> "Scalars":
        af = self.attn_frames
        if af is None:
            af = self.n_steps * cfg.L * cfg.N_KV // cfg.E
        ad = self.attn_dense
        if ad is None:
            ad = 0 if self.mode & T.MODE_SPARSE else 1
        cap = self.kv_cap if self.kv_cap is not None else self.pos0 + self.n_steps
        return replace(self, attn_frames=af, attn_dense=ad, kv_cap=cap)


N_STEPS_MAX = 65535


def probed_steps_max(cfg) -> tuple[int, int, int]:
    """The most steps a call may run at probe level 0, 1, 2 (kernel contract 2.1, ``n_steps``):
    the kernel's ``dk_pack.probed_steps_max`` on its ``dump_geometry`` of the configuration
    (the dump's room in ``sbb`` after the rope table and the status block). A constant of
    the configuration as long as no K/V port shares ``sbb``'s channel (none does at the
    kernel's map of 2026-11-28; were one to, ``kv_bytes`` would come off and the bound would
    need that scalar: refused here)."""
    import dk_pack

    kc = cfg.kc if hasattr(cfg, "kc") else cfg
    if "P" not in kc.p:             # toy-A, the fixture without a memory map
        return (N_STEPS_MAX, dk_pack.N_STEPS_PROBED, dk_pack.N_STEPS_PROBED)
    geom = dk_pack.dump_geometry(kc)
    if geom["dump_shares_kv"]:
        raise ValueError(f"{kc.name}: the dump shares a K/V port's channel: the bound needs kv_bytes")
    return tuple(dk_pack.probed_steps_max(geom, p, 0) for p in (0, 1, 2))


def check_scalars(cfg, sc: Scalars) -> int:
    """Status 1 when a scalar is refused (contract 2.1's last column), else 0. ``CTX_MAX``
    is the rotary table's length ``MAX_POS`` (toy-B 2,048, toy-D 4,096, l1b 65,536):
    contract 4 gives ``CTX_MAX`` for toy-C and l1b only. The steps of a probed call are
    bounded by :func:`probed_steps_max` (the kernel's, with the dump's room)."""
    sc = sc.filled(cfg)
    bad = (sc.n_steps == 0 or sc.n_steps > N_STEPS_MAX
           or sc.n_steps > probed_steps_max(cfg)[min(sc.probe, 2)]
           or sc.pos0 + sc.n_steps > cfg.MAX_POS
           or (not sc.mode & T.MODE_FORCED and sc.tok0 >= cfg.VOCAB)
           or sc.mode >> 3 != 0 or sc.probe > 2
           or sc.attn_frames * cfg.E != sc.n_steps * cfg.L * cfg.N_KV
           or sc.attn_dense != (0 if sc.mode & T.MODE_SPARSE else 1)
           or sc.pos0 + sc.n_steps > sc.kv_cap)     # the call's last token outside the images
    return T.ST_SCALARS if bad else T.ST_OK


# .. words ...........................................................................

def cmd_word(op: int, phase: int, layer: int, flags: int, step: int, a0: int, a1: int) -> int:
    """S1 (contract 3.2): [7:0] opcode, [15:8] phase, [23:16] layer, [31:24] flags,
    [63:32] step, [95:64] arg0, [127:96] arg1."""
    return (op & 0xFF | (phase & 0xFF) << 8 | (layer & 0xFF) << 16 | (flags & 0xFF) << 24
            | (step & 0xFFFFFFFF) << 32 | (a0 & 0xFFFFFFFF) << 64 | (a1 & 0xFFFFFFFF) << 96)


def cmd_fields(w: int) -> dict[str, int]:
    return {"op": w & 0xFF, "phase": w >> 8 & 0xFF, "layer": w >> 16 & 0xFF,
            "flags": w >> 24 & 0xFF, "step": w >> 32 & 0xFFFFFFFF,
            "a0": w >> 64 & 0xFFFFFFFF, "a1": w >> 96 & 0xFFFFFFFF}


def done_word(unit: int, status: int, phase: int, layer: int, value: int = 0,
              inst: int = 0) -> int:
    """S2 (contract 3.2): [63:0] value, [71:64] unit, [79:72] status, [87:80] phase,
    [95:88] layer, [103:96] inst."""
    return (value & M64 | (unit & 0xFF) << 64 | (status & 0xFF) << 72 | (phase & 0xFF) << 80
            | (layer & 0xFF) << 88 | (inst & 0xFF) << 96)


def done_fields(w: int) -> dict[str, int]:
    return {"value": w & M64, "unit": w >> 64 & 0xFF, "status": w >> 72 & 0xFF,
            "phase": w >> 80 & 0xFF, "layer": w >> 88 & 0xFF, "inst": w >> 96 & 0xFF}


def status_word(code: int, unit: int, layer: int, phase: int, step: int) -> int:
    """stat word 1 (3.9): [7:0] code, [15:8] unit, [23:16] layer, [31:24] phase,
    [63:32] step."""
    return (code & 0xFF | (unit & 0xFF) << 8 | (layer & 0xFF) << 16 | (phase & 0xFF) << 24
            | (step & 0xFFFFFFFF) << 32)


def progress_word(step: int, layer: int, phase: int) -> int:
    """stat word 3 (3.9): [31:0] step, [39:32] layer, [47:40] phase."""
    return step & 0xFFFFFFFF | (layer & 0xFF) << 32 | (phase & 0xFF) << 40


# .. the schedule ......................................................................

def arg_value(cfg, kind_val: tuple[int, int], s: int, ly: int, pos0: int, token: int,
              hq_f=(0, 0, 0, 0)) -> int:
    kind, v = kind_val
    if kind == T.K_CONST:
        return v
    if kind == T.K_LAYER:
        return v + ly
    if kind == T.K_GAIN:
        return 2 * ly + v
    if kind == T.K_WBASE:
        return v + ly * cfg.port_beats()["layer"]
    if kind == T.K_POS:
        return pos0 + s + v
    if kind == T.K_TOKEN:
        return token
    if kind == T.K_HQF:
        return v | ((int(hq_f[ly // 4]) >> (8 * (ly % 4))) & 0xFF) << 8
    raise ValueError(f"argument kind {kind}")


def arg_ok(cfg, unit: str, op: str, a0: int, a1: int) -> bool:
    """Whether ``unit`` accepts ``op`` with these counts (:func:`seq_table.ranges`)."""
    r = T.ranges(cfg).get((unit, op))
    if r is None:
        return False

    def one(x, lo, hi, mult, pow2):
        return lo <= x <= hi and x % mult == 0 and (not pow2 or (x & (x - 1)) == 0)

    return (one(a0, r["a0_min"], r["a0_max"], r["a0_mult"], 0)
            and one(a1, r["a1_min"], r["a1_max"], r["a1_mult"], r["a1_pow2"]))


def flags_of(sc: Scalars, pflag: int) -> int:
    f = 0
    if pflag and sc.probe >= pflag:
        f |= T.FLAG_PROBE
    if sc.mode & T.MODE_A4:
        f |= T.FLAG_A4
    if sc.mode & T.MODE_SPARSE:
        f |= T.FLAG_SPARSE
    if sc.mode & T.MODE_FORCED:
        f |= T.FLAG_FORCED
    return f


#: the error policy (one place, the kernel study's 3.9 is being revised): what changes in
#: the commands written after the call's first refusal. 0: nothing (the call runs to its end,
#: EMBED fed 0); 1: the same, every such command flagged VOID (FLAG_VOID), so that a unit
#: does no work and no memory access for it and writes stub frames (the review's
#: direction). In both, END is written unflagged and every count of the graph holds.
POLICIES = (0, 1)


def policy_flags(policy: int, refused: bool) -> int:
    """Extra flag bits of a command written after a refusal (``refused``) under
    ``policy``."""
    return T.FLAG_VOID if policy == 1 and refused else 0


def phase_cmds(cfg, sc: Scalars, ph: str, ly: int, s: int, token: int, extra: int = 0
               ) -> list[tuple[str, str, int]]:
    """``(unit, op, word)`` of phase ``ph`` at layer ``ly`` of step ``s``, in the order
    written; rows gated off by the probe level are left out. Raises ``ValueError`` on a
    count the unit does not accept (a table or configuration defect: :func:`validate`)."""
    out = []
    for c in T.phases(cfg)[ph]:
        if c.when and sc.probe < c.when:
            continue
        a0 = arg_value(cfg, c.a0, s, ly, sc.pos0, token, sc.hq_f)
        a1 = arg_value(cfg, c.a1, s, ly, sc.pos0, token, sc.hq_f)
        if not arg_ok(cfg, c.unit, c.op, a0, a1):
            raise ValueError(f"{c.unit} {c.op} a0={a0} a1={a1} out of its range "
                             f"({ph}, layer {ly}, step {s})")
        w = cmd_word(T.OPC[(c.unit, c.op)], T.PH[ph], ly, flags_of(sc, c.pflag) | extra, s,
                     a0, a1)
        out.append((c.unit, c.op, w))
    return out


def validate(cfg, sc: Scalars) -> int:
    """The check before the first command: every count of the call's fixed command set
    (every phase at every layer; the step and the token arguments at their extremes) in
    its unit's range. 7 (unit 0, the sequencer's own) when one is not: a table defect,
    found before anything is issued."""
    sc = sc.filled(cfg)
    try:
        for s in {0, sc.n_steps - 1}:
            for ph, ly in T.step_phases(cfg):
                for tok in {0, cfg.VOCAB - 1}:
                    phase_cmds(cfg, sc, ph, ly, s, tok)
    except ValueError:
        return T.ST_REFUSED
    return T.ST_OK


def end_word(sc: Scalars) -> int:
    return cmd_word(T.OP_END, T.PH["END"], 0, flags_of(sc, 0), sc.n_steps, 0, 0)


# .. the sequencer ......................................................................

Respond = Callable[[str, int], list[int]]


@dataclass
class SeqResult:
    cmds: dict[str, list[int]] = field(default_factory=dict)   # port -> words in order
    stat: list[tuple[int, int]] = field(default_factory=list)   # (word, value) in order
    status: int = 0
    steps_done: int = 0
    tokens: list[int] = field(default_factory=list)            # argmax values seen
    #: the command bus (command port, word) and the done bus (done port, token) in the
    #: order written and answered: the HLS task's two bus streams (cmd_demux, done_merge)
    cmd_bus: list[tuple[int, int]] = field(default_factory=list)
    done_bus: list[tuple[int, int]] = field(default_factory=list)
    words: dict[int, int] = field(default_factory=dict)        # final stat image


class RefSeq:
    """The golden sequencer (module docstring). ``respond(port, word)`` returns the done
    tokens the units send for one command word on a command port (``[]`` for ``w_rd``);
    ``respond_end(port)`` the END tokens of a done port."""

    def __init__(self, cfg, sc: Scalars, policy: int = 1):
        self.cfg, self.sc = cfg, sc.filled(cfg)
        self.policy = policy
        self.units = T.units(cfg)
        self.by_name = {u.name: u for u in self.units}
        self.sw = T.stat_words(cfg)

    def run(self, respond: Respond, respond_end: Callable[[str], list[int]]) -> SeqResult:
        cfg, sc = self.cfg, self.sc
        res = SeqResult(cmds={u.name: [] for u in self.units if u.commanded})
        cport = {u.name: i for i, u in enumerate([u for u in self.units if u.commanded])}
        dport = {u.name: i for i, u in enumerate([u for u in self.units if u.done])}
        issued = {u.name: 0 for u in self.units}
        first: tuple | None = None

        st = check_scalars(cfg, sc)
        if st:
            first = (st, 0, 0, 0, 0)
        elif validate(cfg, sc):
            first = (T.ST_REFUSED, 0, 0, 0, 0)
        token = sc.tok0
        steps_done = sc.n_steps if first is None else 0
        if first is not None:            # no step runs: DRAIN the engines, then END (3.9)
            for unit in ("d_qkv", "d_anorm"):
                w = cmd_word(T.OPC[(unit, "DRAIN")], T.PH["END"], 0, flags_of(sc, 0), 0, 0,
                             sc.attn_frames)
                res.cmds[unit].append(w)
                res.cmd_bus.append((cport[unit], w))
                issued[unit] += 1
                toks = respond(unit, w)
                res.done_bus += [(dport[unit], tw) for tw in toks]
        else:
            for s in range(sc.n_steps):
                tok_in = token if s == 0 or first is None else 0
                if sc.mode & T.MODE_FORCED:
                    tok_in = 0                 # unused: the reader takes forced[s]
                elif tok_in >= cfg.VOCAB:      # an argmax out of range: dk_seq's own 7
                    if first is None:
                        first = (T.ST_REFUSED, 0, 0, T.PH["EMBED"], s)
                        steps_done = s
                    tok_in = 0
                for ph, ly in T.step_phases(cfg):
                    cands = []                 # (a stray token, issue order, status tuple)
                    extra = policy_flags(self.policy, first is not None)
                    n_bus = len(res.done_bus)
                    for unit, op, w in phase_cmds(cfg, sc, ph, ly, s, tok_in, extra):
                        res.cmds[unit].append(w)
                        res.cmd_bus.append((cport[unit], w))
                        issued[unit] += 1
                        u = self.by_name[unit]
                        toks = respond(unit, w) if u.done else []
                        res.done_bus += [(dport[unit], tw) for tw in toks]
                        want = T.expr(cfg, u.ntok) if u.done else 0
                        for k in range(max(want, len(toks))):
                            code = self._check(u, toks[k] if k < len(toks) else None,
                                               T.PH[ph], ly, k)
                            if code:
                                cands.append((False, len(cands),
                                              (code, u.uid, ly, T.PH[ph], s)))
                            if unit == "d_argmax" and k == 0 and k < len(toks):
                                token = T_value(toks[0])
                                res.tokens.append(token)
                    # attn_rmux's early status token (S34, 9 at the refusal): before the
                    # phase's last token on the done bus, read at the barrier
                    early = getattr(respond, "early", lambda *a: [])(ph, s, ly)
                    if early:
                        at = max(n_bus, len(res.done_bus) - 1)
                        res.done_bus[at:at] = [(dport["attn_rmux"], tw) for tw in early]
                    # a stray token (no command of the phase owns it: contract 3.9's 4, after
                    # every other code but 8; HLS: taken once every row is written and none
                    # is owed): after the phase's last token
                    for unit, tw in getattr(respond, "stray", lambda *a: [])(ph, s, ly):
                        res.done_bus.append((dport[unit], tw))
                        cands.append((True, 10 ** 6, (T.ST_ORDER, self.by_name[unit].uid, ly,
                                                        T.PH[ph], s)))
                    if first is None and cands:
                        # the first-issued command with a nonzero code (the kernel's
                        # dk_graph at edc092d: commands go out in dataflow order, so in a
                        # one-fault call it is the root; a stray token after every one)
                        first = min(cands)[2]
                        steps_done = s
                    elif first is None and any(done_fields(tw)["status"] for tw in early):
                        first = (T.ST_KVREAD, self.by_name["attn_rmux"].uid, ly, T.PH[ph], s)
                        steps_done = s
                    res.stat.append((self.sw["progress"], progress_word(s, ly, T.PH[ph])))
        # END
        words = {i: 0 for i in range(self.sw["n_words"])}
        best = None
        for u in self.units:
            if u.commanded:
                res.cmds[u.name].append(end_word(sc))
                res.cmd_bus.append((cport[u.name], end_word(sc)))
        for u in self.units:
            if not u.done:
                continue
            toks = respond_end(u.name)
            res.done_bus += [(dport[u.name], tw) for tw in toks]
            want = T.expr(cfg, u.end_tok)
            mg = T.expr(cfg, u.merged)
            for k in range(max(want, len(toks))):
                tw = toks[k] if k < len(toks) else None
                code = end_code(u.uid, tw, k, want, mg)
                if tw is not None and code != T.ST_ORDER:
                    f = done_fields(tw)
                    base = int(u.end_base)
                    if base:     # placed by its own fields: base + counter lstride + inst
                        words[base + f["layer"] * int(u.end_lstride) + f["inst"]] = f["value"]
                    elif f["value"] != issued[u.name] and not code:
                        code = T.ST_ORDER
                if code and best is None:
                    best = (code, u.uid, done_fields(tw)["layer"] if tw is not None else 0,
                            T.PH["END"], sc.n_steps)
        if best is not None and first is None:
            first = best
        res.status = 0 if first is None else status_word(*first)
        res.steps_done = steps_done
        words[0] = T.STAT_MAGIC
        words[1] = res.status
        words[2] = steps_done
        words[3] = res.stat[-1][1] if res.stat else 0
        for k, v in (("eos", sc.eos), ("mode", sc.mode), ("probe", sc.probe),
                     ("n_steps", sc.n_steps), ("pos0", sc.pos0)):
            words[self.sw[k]] = v
        for i in range(self.sw["n_words"]):
            res.stat.append((i, words[i]))
        res.words = words
        return res

    def _check(self, u, tw, phase: int, layer, k: int) -> int:
        return token_code(tw, u.uid, T.expr(self.cfg, u.merged), phase, layer, k)


def token_code(tw: int | None, uid: int, merged: int, phase: int, layer: int | None,
               k: int) -> int:
    """The status the ``k``-th token of a command (or of END) gives: its own status field,
    or 4 when it is missing or out of order (its unit, phase, layer, unless ``None``, or
    inst ``k % merged`` is not the command's)."""
    if tw is None:
        return T.ST_ORDER
    f = done_fields(tw)
    bad = (f["unit"] != uid or f["phase"] != phase or f["inst"] != k % merged
           or (layer is not None and f["layer"] != layer))
    return T.ST_ORDER if bad else f["status"]


def end_code(uid: int, tw: int | None, k: int, want: int, merged: int) -> int:
    """The status the ``k``-th END token of a port gives: 4 when it is missing, past the
    port's count, not its unit's or phase 15's, or its inst or counter (layer field) out of
    range (a merged port's tokens come in any order and are placed by these fields), else
    its own status field."""
    if tw is None or k >= want:
        return T.ST_ORDER
    f = done_fields(tw)
    bad = (f["unit"] != uid or f["phase"] != T.PH["END"] or f["inst"] >= merged
           or f["layer"] * merged >= want)
    return T.ST_ORDER if bad else f["status"]


def T_value(tw: int) -> int:
    return done_fields(tw)["value"] & 0xFFFFFFFF


# .. a responder for the sequencer alone (the HLS task's bench uses the same rules) ......

@dataclass
class Plant:
    """A planted status: the ``k``-th command (0-based, over the call) to ``unit`` answers
    ``code`` (or, with ``code == -1``, a token with the wrong layer: status 4 at dk_seq)."""

    unit: str
    k: int
    code: int


def token_of(cfg, s: int) -> int:
    """The argmax the stand-in responder reports at step ``s`` (a seeded sequence)."""
    return (s * 7919 + 13) % cfg.VOCAB


class Responder:
    """Units that answer every command with the contract's done tokens (S2), with planted
    statuses: the reference for the HLS bench. Counters at END:
    kv_mem ``j`` counter ``c`` = 2000 + 10 c + j, kv_app ``j`` = 3000 + j, attn_rmux ``e``
    counter ``c`` = 4000 + 10 c + e, d_probe 5000; every other unit its command count."""

    def __init__(self, cfg, plants: list[Plant] = ()):
        self.cfg = cfg
        self.units = {u.name: u for u in T.units(cfg)}
        self.count = {n: 0 for n in self.units}
        self.plants = {(p.unit, p.k): p.code for p in plants}
        self.steps = 0

    def __call__(self, unit: str, w: int) -> list[int]:
        u = self.units[unit]
        f = cmd_fields(w)
        k = self.count[unit]
        self.count[unit] += 1
        code = self.plants.get((unit, k), 0)
        out = []
        for i in range(T.expr(self.cfg, u.ntok)):
            value = token_of(self.cfg, f["step"]) if unit == "d_argmax" else 0
            layer = f["layer"] + (1 if code == -1 and i == 0 else 0)
            out.append(done_word(u.uid, max(code, 0) if i == 0 else 0, f["phase"],
                                 layer & 0xFF, value, i % T.expr(self.cfg, u.merged)))
        return out

    def early(self, ph: str, s: int, ly: int) -> list[int]:
        """attn_rmux's early status-9 tokens of this phase (a plant ``("rmux", phase
        index)`` with ``k`` the call's phase index ``s * (4 L + 2) + i``)."""
        i = T.step_phases(self.cfg).index((ph, ly))
        n = s * len(T.step_phases(self.cfg)) + i
        if ("attn_rmux_early", n) in self.plants:
            return [done_word(self.units["attn_rmux"].uid, T.ST_KVREAD, T.PH[ph], ly, 0, 0)]
        return []

    def stray(self, ph: str, s: int, ly: int) -> list[tuple[str, int]]:
        """A stray token after this phase's last (a plant ``("stray:<unit>", phase index)``):
        a done token on ``unit``'s port that no command of the phase owns."""
        i = T.step_phases(self.cfg).index((ph, ly))
        n = s * len(T.step_phases(self.cfg)) + i
        return [(p.split(":", 1)[1], done_word(self.units[p.split(":", 1)[1]].uid, 0, T.PH[ph],
                                               ly, 0, 0))
                for (p, k) in self.plants if p.startswith("stray:") and k == n]

    def end(self, unit: str) -> list[int]:
        u = self.units[unit]
        n, mg = T.expr(self.cfg, u.end_tok), T.expr(self.cfg, u.merged)
        out = []
        for t in range(n):
            j, c = t % mg, t // mg
            if unit == "kv_mem":
                v = 2000 + 10 * c + j
            elif unit == "kv_app":
                v = 3000 + j
            elif unit == "attn_rmux":
                v = 4000 + 10 * c + j
            elif unit == "d_probe":
                v = 5000
            else:
                v = self.count[unit]
            code = self.plants.get((unit, -1), 0)
            out.append(done_word(u.uid, code if t == 0 else 0, T.PH["END"], c, v, j))
        return out


__all__ = ["POLICIES", "policy_flags", "Plant", "RefSeq", "Responder", "Scalars", "SeqConfig", "SeqResult", "arg_ok",
           "arg_value", "check_scalars", "cmd_fields", "cmd_word", "config", "done_fields",
           "done_word", "end_code", "end_word", "phase_cmds", "progress_word", "status_word",
           "token_of", "validate"]


# .. the status block's client on sb_rw (kernel contract 3.10; hw/glue/glue.h::st_sb) .......

def sb_req_word(off: int, beats: int, write: bool, eoc: bool) -> int:
    """A small-buffer request header: [31:0] byte offset, [47:32] beats, [48] write, [49]
    end of call, [256] last (not on a write's header: its data beats follow)."""
    return (off & 0xFFFFFFFF | (beats & 0xFFFF) << 32 | int(write) << 48 | int(eoc) << 49
            | int(not write) << 256)


class StatClient:
    """``dk_seq``'s status block through ``sb_rw`` as its client 2: what `st_sb` sends on
    S43 for a call's stat words ``(index, value, last)`` and what the buffer's block holds
    afterwards. ``status(n)`` is the master's status for the n-th write request (0: taken)."""

    def __init__(self, n_words: int, base: int, magic: int = T.STAT_MAGIC, unit: int = 24):
        self.nw, self.base, self.magic, self.unit = n_words, base, magic, unit

    def run(self, words, status=lambda n: 0):
        req, block, n_wr = [], [0] * (4 * ((self.nw + 3) // 4)), 0
        last_bit = 1 << 256

        def write(beats: list[int]):
            nonlocal n_wr
            req.append(sb_req_word(self.base, len(beats), True, False))
            req.extend(b | (last_bit if i == len(beats) - 1 else 0) for i, b in enumerate(beats))
            st = status(n_wr)
            n_wr += 1
            if st == 0:
                for i, b in enumerate(beats):
                    for k in range(4):
                        block[4 * i + k] = b >> (64 * k) & M64
            return st

        final = []
        for idx, val, last in words:
            if not final and idx != 0:
                if idx == 3:                        # a progress word: beat 0
                    write([self.magic | (val & M64) << 192])
                continue
            final.append(val & M64)
        st = 0
        if final:
            pad = final + [0] * (-len(final) % 4)
            beats = [sum(pad[4 * i + k] << (64 * k) for k in range(4))
                     for i in range(len(pad) // 4)]
            st = write(beats)
            if st != 0 and final[1] == 0:           # the refused write, recorded
                write([beats[0] | status_word(st, self.unit, 0, T.PH["END"], 0) << 64])
        req.append(sb_req_word(0, 0, False, True))
        return req, block

