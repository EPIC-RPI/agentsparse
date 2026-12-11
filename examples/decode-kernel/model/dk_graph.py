"""dk_graph: the decode kernel's task graph as an executable frame-count model (contract
2.2, 2.3, 3.9; a review).

The emulator (`dk_emu`) defines values; this module defines what moves: every unit,
every stream with its producer and consumer, every command with the frames it reads and
writes, the attention engines' counted frames, the memory tasks' bursts and end words,
and the END tokens. It runs a call (the reference command sequence of 2.3, from
:func:`schedule`) with or without injected faults and reports whether

- every task reaches its end and the sequencer returns,
- every FIFO is empty at the end,
- the status word is the first refusal's (code, unit, phase, layer, step),
- every memory write is one a clean call makes, and none carries data computed from a
  refused unit's output.

It has two rules. ``"void"`` is the rule of 3.9 as revised after a review, and what the
model shows it needs:

1. **Every command moves the same frames whatever its status**; a refused command (or one
   with a stub input, status 8) still reads every input frame its plan names and writes
   every output frame, as a one-word **stub**. On a one-word stream (``xs``, ``asig``, the
   acknowledgements, the token words) the stub is the word with its stub bit set, so every
   stub is detectable.
2. **A unit's status is fixed at its first output**; later inputs only raise a 0.
3. **No side effect on a nonzero status, a void command or a stub input**: no memory
   write (``kv_app`` issues no burst but still acknowledges; ``d_probe`` writes no record)
   and no memory read.
4. **State**: a unit's state is invalid after reset and after a refused or void load
   (``lin4``'s activation RAM by ``LOADX``, ``d_state``'s ``h`` by ``LOAD``/``ADD``), and
   ``lin4``'s vector after every ``RUN`` (one RUN a LOADX, whatever the RUN's status or
   VOID flag: `lin4` U1); a command that reads invalid state (a ``RUN`` before any
   ``LOADX``, a second ``RUN`` on one ``LOADX``) answers 8 with stubs.
5. **The sequencer** records the first refusal: in the earliest phase with a nonzero
   token, the first-issued command with a nonzero code (the root in a one-fault call,
   since commands go out in dataflow order; of two independent faults in a phase, the
   earlier-issued); an early status-9 token counts only when no command of that phase
   answered nonzero. From the next phase on it issues every remaining command
   with the **VOID** flag; a void command does no work, touches no memory, writes stubs and
   answers 0. Every count in the graph (``attn_frames`` included) still holds.
6. **Status 1** (the call's scalars, :func:`scalar_refusals` among them): ``d_qkv DRAIN``
   and ``d_anorm DRAIN`` with the ``attn_frames`` scalar feed and read that many stub
   frames per engine, then END.
7. **``attn_rmux``** answers a refused request with exactly ``beats`` zero-valued beats,
   ``last`` on the final one (the unit routes responses by count: an empty answer would
   hang it; the engine asserts the length), and sends a
   status-9 token on S34 at the refusal, before the first zero beat (read by ``dk_seq``
   after the phase's last token), not only at END: without it the call runs on with the
   zero responses' results. The model's FIFOs are causal, so the token is there; in the
   top it holds because S34 has no more latency than any one of the three FIFOs the
   refusal's effect passes through (contract 3.9, point 5).
8. **An acknowledgement with a status** (S18) makes ``d_qkv`` stub its later outputs
   without setting its own status: the appender reports (`dk-seq`'s finding).

END counters: ``kv_mem[j]`` five tokens on S35, ``attn_rmux[e]`` three on S34; both can
arrive before END is issued.

A stub is identified by its mark, whatever its length (contract 3.9, point 9): whenever a
task's status is nonzero the last word of each output frame carries the mark, so a
streaming task's stub (some words, then a marked last word), a status-3 frame found bad
mid-frame and a one-word stub are the same frame here, and every consumer answers 8 to it.
``kv_mem`` refuses only as a backstop (``Fault("kvmem")``; ``attn_rmux`` makes the same
checks first) and bounds every write (``Fault("kvwrite")``: SLVERR, status 5 at
``kv_app``); a token nothing owes is status 4 (``Fault("spurious")``). The order of a plan's steps is not normative
(point 10), except ``d_qkv``'s S17 before S18.

``"stop"`` (3.9 as written at K1 Part A: start no
further phase, END at once, refused outputs zero-filled to their count). The second is
kept so that the tests show the model sees its two failures: the hang (the engines short
of ``cfg_frames``, ``xs`` stranded across the barrier) and ``kv_app``'s write at byte 0.

**What the model is.** FIFOs are unbounded and hold frames, not words: a frame is
``DATA`` (the right length, values of a good call), ``ZERO`` (the right length, zero
values: the ``stop`` rule's refused output) or ``STUB`` (one word with ``last``). A
consumer detects a stub by its length only, so a stub on a one-word stream (``xs``,
``asig``, acknowledgements) is not detected and counts as data computed from a refusal
(tainted); so is a ``ZERO`` frame. Capacity deadlocks (a full FIFO) are outside it: the
TAPA graph's depths are the kernel-level flow's (dk-seq's threaded software kernel
with bounded FIFOs covers them). A word on one FIFO is assumed visible to its reader before
any word written causally later on a path of several other FIFOs (the ``attn_rmux``
early status token, below).

Pure Python, no NumPy and no framework: `dk-seq` and the unit studies vendor this
file with `dk_config.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# .. ids (contract 2.3, 3.2) ...............................................................

UNIT_ID = {"dk_seq": 0, "d_embed": 1, "d_state": 2, "d_norm": 3, "d_quant": 4, "lin4": 5,
           "w_rd": 6, "d_rscale": 7, "d_rope": 8, "d_qkv": 9, "kv_app": 10, "kv_mem": 11,
           "attn": 12, "attn_rmux": 13, "d_anorm": 14, "d_swiglu": 15, "d_argmax": 16,
           "d_probe": 17, "g_rd": 18, "r_rd": 19, "d_had": 20, "e_rd": 21, "t_rd": 22,
           "sb_rd": 23, "sb_rw": 24}
#: the small-buffer masters' clients, by request-stream element (contract 2.1 as revised
#: 2026-11-28: 33 HBM masters at most): sb_rd on `sba` (S41 requests, S42 responses),
#: sb_rw on `sbb` (S43, S44)
SB_CLIENTS = {"sb_rd": ("e_rd", "g_rd", "t_rd"), "sb_rw": ("r_rd", "d_probe", "dk_seq")}
SB_STREAMS = {"sb_rd": ("S41", "S42"), "sb_rw": ("S43", "S44")}
PHASE = {"EMBED": 0, "ATTN": 1, "OPROJ": 2, "MLP": 3, "DOWN": 4, "HEAD": 5, "END": 15}
#: status codes (3.9) in precedence order (the first condition met wins)
PRECEDENCE = (7, 8, 2, 5, 9, 6, 3)
SITE_IN = {0: "S5", 1: "S6", 2: "S5", 3: "S38", 4: "S5"}   # d_quant site -> input stream
DEST_OUT = {"qkv": "S12", "res": "S13", "gu": "S14", "logit": "S15"}

DATA, ZERO, STUB = "data", "zero", "stub"
#: tasks that stream their output while reading: their stub is the words written so far
#: (here: the whole count) with the last word marked (3.9 point 9); the others write one word
STREAMING = ("d_rope", "d_rscale", "d_swiglu", "d_had", "lin4")   # lin4: S11 rows, bit 127
REQ_BEATS = (16, 1)        # a raw page is read as requests of 16, 16, 16, 16 and 1 beats


@dataclass
class Frame:
    kind: str = DATA
    words: int = 2                 # >1: a framed stream (a stub is detectable); 1: unframed
    taint: bool = False            # computed from a refused unit's output
    ident: tuple = ()
    den0: bool = False             # an engine's refused frame (spa_check): den = 0
    port: int = -1                 # K/V frames and requests: the KV head
    full: bool = False             # a stub of a streaming task: full length, last word marked
    bad: bool = False              # a request outside its port's image (planted)
    eoc: bool = False              # the engine's end-of-call word (S23, S25)
    end: bool = False              # kv_app's end word to kv_mem (S19)
    beats: int = 1                 # K/V requests: beats asked for
    last: bool = False             # K/V responses: the request's final beat
    wr: bool = False               # S43: a write request's header; its data frame follows

    @property
    def tainted(self) -> bool:
        return self.taint or self.kind == ZERO


@dataclass
class Cmd:
    unit: str
    inst: int
    op: str
    phase: str
    step: int
    layer: int
    arg: dict = field(default_factory=dict)
    probe: bool = False            # the PROBE flag (C25)
    void: bool = False             # the VOID flag (3.9 as revised: after the first refusal)
    seq: int = 0                   # issue order in the call

    @property
    def name(self) -> str:
        return f"{self.unit}[{self.inst}]"


@dataclass(frozen=True)
class Fault:
    """One planted fault. ``where`` is ``"cmd"`` (the ``n``-th command issued in the call,
    0-based, refused by its unit with ``code``), ``"engine"`` (engine ``inst``'s frame ``n``
    is refused by the unit: its answer has ``den = 0``), ``"rmux"`` (engine ``inst``'s
    request ``n`` is outside its port's image) or ``"scalars"`` (the call's scalars are
    refused: status 1), ``"kvmem"`` (``kv_mem[inst]``'s ``n``-th read request refused by
    ``kv_mem`` alone: the backstop, unreachable when ``attn_rmux`` applies the same checks),
    ``"kvwrite"`` (``kv_app[inst]``'s ``n``-th append lies past ``kv_bytes``: refused whole
    before any burst, status 5), ``"kvburst"`` (``kv_mem`` refuses a burst: the backstop,
    SLVERR) or ``"spurious"`` (the unit of the ``n``-th command answers a second done
    token: status 4) or ``"sbmux"`` (small-buffer master ``inst`` (0 ``sb_rd``, 1 ``sb_rw``)
    refuses the request of the ``n``-th command: status 9 at that client)."""

    where: str
    n: int = 0
    code: int = 7
    inst: int = 0


@dataclass
class Graph:
    """Configuration of one call: dimensions from `dk_config`, ``E`` engines, ``R``
    K/V read requests per engine frame (the model's count; the unit's own count varies)."""

    L: int
    N_KV: int
    P: int
    E: int
    HAD: bool
    n_steps: int
    probe: int = 0
    R: int = 2
    attn_frames: int | None = None          # the scalar; None: the right value
    pos0: int = 0                           # tokens already in the cache (scalar pos0)
    kv_cap: int | None = None               # the scalar kv_cap; None: room for the call
    kv_bytes: int = 0                       # the scalar kv_bytes (a K/V port's image bytes)
    forced: bool = False                    # mode FORCED: e_rd also reads the forced token
    dump: dict | None = None                # dk_pack.dump_geometry of the point; None: no bound
    HADQ: bool = False                      # d_quant's site 3 is d_hadq's: S7 in, no d_had
    early_header: bool = False              # planted: a write client sends its header before
    #                                         it holds the frame (dk-mem TB_DEFECT 11)

    @classmethod
    def of(cls, cfg, *, E: int, n_steps: int, probe: int = 0, **kw) -> "Graph":
        if "dump" not in kw:
            import dk_pack

            kw["dump"] = dk_pack.dump_geometry(cfg)
        kw.setdefault("HADQ", bool(cfg.p.get("HAD")) and bool(cfg.p.get("HADQ")))
        return cls(L=cfg.L, N_KV=cfg.N_KV, P=cfg.P, E=E, HAD=bool(cfg.p.get("HAD")),
                   n_steps=n_steps, probe=probe, **kw)

    @property
    def frames_per_engine(self) -> int:
        if self.attn_frames is not None:
            return self.attn_frames
        return self.n_steps * self.L * self.N_KV // self.E


# .. the reference command sequence (contract 2.3) .........................................


def scalar_refusals(g: Graph) -> list[str]:
    """The call-start checks of the scalars the model holds (contract 2.1; ``dk_seq``'s,
    before any command; any of them is status 1): the K/V images' tail room,
    ``pos0 + n_steps <= kv_cap`` (the call's last token, position ``pos0 + n_steps - 1``,
    must lie in every image: a call merely too long would otherwise write its last
    layers' tails into the next layer's image, inside ``kv_bytes``, where ``kv_app``'s
    bound does not see it); and the dump's room, ``n_steps <= dk_pack.probed_steps_max``
    (``N_STEPS_PROBED`` at a probe level above 0, and no more records than the dump's
    pseudo-channel holds after the status block and, at ``l1b``, ``kv_7``'s image:
    ``kv_bytes``)."""
    out = []
    if g.kv_cap is not None and g.pos0 + g.n_steps > g.kv_cap:
        out.append(f"pos0 + n_steps = {g.pos0 + g.n_steps} > kv_cap = {g.kv_cap}")
    if g.dump is not None:                 # the dump's room on its channel (contract 2.1)
        import dk_pack

        most = dk_pack.probed_steps_max(g.dump, g.probe, g.kv_bytes)
        if g.n_steps > most:
            out.append(f"n_steps = {g.n_steps} > {most} probed steps (probe {g.probe}, "
                       f"kv_bytes {g.kv_bytes})")
    return out


def instances(g: Graph) -> dict[str, int]:
    """Commanded units and their instance counts."""
    out = {u: 1 for u in ("e_rd", "d_embed", "d_state", "d_norm", "d_quant", "lin4",
                          "d_rscale", "d_rope", "t_rd", "d_qkv", "d_anorm", "d_swiglu",
                          "d_argmax", "d_probe", "g_rd", "r_rd")}
    out["w_rd"] = g.P
    out["kv_app"] = g.N_KV
    if g.HAD and not g.HADQ:
        out["d_had"] = 1                    # HADQ: d_quant (d_hadq) reads S7 itself
    return out


def schedule(g: Graph) -> list[tuple[str, int, int, list[Cmd]]]:
    """``(phase, step, layer, commands in the order written)`` of every phase of the call."""
    out = []

    def C(unit, op, ph, s, l, inst=0, probe=False, **arg):
        return Cmd(unit, inst, op, ph, s, l, arg, probe)

    def w(ph, s, l):
        return [C("w_rd", "STREAM", ph, s, l, inst=k) for k in range(g.P)]

    p1, p2 = g.probe >= 1, g.probe >= 2
    for s in range(g.n_steps):
        out.append(("EMBED", s, 0, [C("e_rd", "EMBED", "EMBED", s, 0),
                                    C("d_embed", "EMBED", "EMBED", s, 0),
                                    C("d_state", "LOAD", "EMBED", s, 0),
                                    C("d_probe", "TOKIN", "EMBED", s, 0)]))
        for l in range(g.L):
            a = [C("d_state", "EMIT", "ATTN", s, l, probe=p1)]
            if p1:
                a.append(C("d_probe", "BLOCK_IN", "ATTN", s, l))
            a += [C("g_rd", "ROW", "ATTN", s, l), C("d_norm", "NORM", "ATTN", s, l),
                  C("d_quant", "QUANT", "ATTN", s, l, probe=p2, site=0)]
            if p2:
                a.append(C("d_probe", "TAP", "ATTN", s, l, site=0))
            a += [C("lin4", "LOADX", "ATTN", s, l), C("lin4", "RUN", "ATTN", s, l)]
            a += w("ATTN", s, l)
            a += [C("d_rscale", "SCALE", "ATTN", s, l, dest="qkv"),
                  C("r_rd", "ROW", "ATTN", s, l), C("d_rope", "ROPE", "ATTN", s, l),
                  C("t_rd", "ROW", "ATTN", s, l),
                  C("d_qkv", "BUILD", "ATTN", s, l, probe=p2)]
            a += [C("kv_app", "APPEND", "ATTN", s, l, inst=j) for j in range(g.N_KV)]
            if p2:
                a.append(C("d_probe", "QCODES", "ATTN", s, l))
            a += [C("d_anorm", "ANORM", "ATTN", s, l),
                  C("d_quant", "QUANT", "ATTN", s, l, probe=p2, site=1)]
            if p2:
                a.append(C("d_probe", "TAP", "ATTN", s, l, site=1))
            a.append(C("lin4", "LOADX", "ATTN", s, l))
            out.append(("ATTN", s, l, a))
            out.append(("OPROJ", s, l, [C("lin4", "RUN", "OPROJ", s, l)] + w("OPROJ", s, l)
                        + [C("d_rscale", "SCALE", "OPROJ", s, l, dest="res"),
                           C("d_state", "ADD", "OPROJ", s, l)]))
            m = [C("d_state", "EMIT", "MLP", s, l), C("g_rd", "ROW", "MLP", s, l),
                 C("d_norm", "NORM", "MLP", s, l),
                 C("d_quant", "QUANT", "MLP", s, l, probe=p2, site=2)]
            if p2:
                m.append(C("d_probe", "TAP", "MLP", s, l, site=2))
            m += [C("lin4", "LOADX", "MLP", s, l), C("lin4", "RUN", "MLP", s, l)]
            m += w("MLP", s, l)
            m += [C("d_rscale", "SCALE", "MLP", s, l, dest="gu"),
                  C("d_swiglu", "SWIGLU", "MLP", s, l)]
            if g.HAD and not g.HADQ:
                m.append(C("d_had", "HAD", "MLP", s, l))
            m.append(C("d_quant", "QUANT", "MLP", s, l, probe=p2, site=3))
            if p2:
                m.append(C("d_probe", "TAP", "MLP", s, l, site=3))
            m.append(C("lin4", "LOADX", "MLP", s, l))
            out.append(("MLP", s, l, m))
            out.append(("DOWN", s, l, [C("lin4", "RUN", "DOWN", s, l)] + w("DOWN", s, l)
                        + [C("d_rscale", "SCALE", "DOWN", s, l, dest="res"),
                           C("d_state", "ADD", "DOWN", s, l)]))
        h = [C("d_state", "EMIT", "HEAD", s, g.L, probe=p1)]
        if p1:
            h.append(C("d_probe", "BLOCK_IN", "HEAD", s, g.L))
        h += [C("g_rd", "ROW", "HEAD", s, g.L), C("d_norm", "NORM", "HEAD", s, g.L),
              C("d_quant", "QUANT", "HEAD", s, g.L, probe=p2, site=4)]
        if p2:
            h.append(C("d_probe", "TAP", "HEAD", s, g.L, site=4))
        h += [C("lin4", "LOADX", "HEAD", s, g.L), C("lin4", "RUN", "HEAD", s, g.L)]
        h += w("HEAD", s, g.L)
        h += [C("d_rscale", "SCALE", "HEAD", s, g.L, dest="logit"),
              C("d_argmax", "ARGMAX", "HEAD", s, g.L), C("d_probe", "TOKEN", "HEAD", s, g.L)]
        out.append(("HEAD", s, g.L, h))
    n = 0
    for _, _, _, cmds in out:
        for c in cmds:
            c.seq, n = n, n + 1
    return out


# .. what one command moves ..................................................................


def plan(g: Graph, c: Cmd) -> list[tuple]:
    """The command's micro-steps, in order: ``("in", stream, frames, words)``, ``("out",
    stream, frames, words)``, ``("write", kind)`` (a memory write), ``("read", kind)``.
    ``words`` 1 marks an unframed stream (a stub is not detectable there)."""
    u, op = c.unit, c.op
    KV, E = g.N_KV, g.E
    if op == "DRAIN":                                # status 1 (3.9 as revised)
        n = c.arg["frames"]          # round by round: frame k to every engine, then k + 1
        if u == "d_qkv":
            return [("out", f"S22.{e}", 1, 2, e) for _ in range(n) for e in range(E)]
        return [("in", f"S27.{e}", 1, 2) for _ in range(n) for e in range(E)]
    if u == "e_rd":                     # forced: the beat holding forced[step], then the row
        req = [("out", "S41.0", 1, 2, c.seq), ("in", "S42.0", 1, 2)]
        return req * (2 if g.forced else 1) + [("out", "S39", 1, 2), ("out", "S33", 1, 1)]
    if u == "d_embed":
        return [("in", "S39", 1, 2), ("out", "S3", 1, 2)]
    if u == "d_state":
        if op == "LOAD":
            return [("in", "S3", 1, 2)]
        if op == "ADD":
            return [("in", "S13", 1, 2)]
        return [("out", "S4", 1, 2)] + ([("out", "S29", 1, 2)] if c.probe else [])
    if u == "g_rd":
        return [("out", "S41.1", 1, 2, c.seq), ("in", "S42.1", 1, 2), ("out", "S36", 1, 2)]
    if u == "r_rd":
        return [("out", "S43.0", 1, 2, c.seq), ("in", "S44.0", 1, 2), ("out", "S37", 1, 2)]
    if u == "t_rd":
        return [("out", "S41.2", 1, 2, c.seq), ("in", "S42.2", 1, 2), ("out", "S40", 1, 2)]
    if u == "d_norm":
        return [("in", "S4", 1, 2), ("in", "S36", 1, 2), ("out", "S5", 1, 2)]
    if u == "d_quant":
        src = SITE_IN[c.arg["site"]] if (c.arg["site"] != 3 or (g.HAD and not g.HADQ)) else "S7"
        return ([("in", src, 1, 2), ("out", "S8", 1, 2), ("out", "S9", 1, 1)]
                + ([("out", "S30", 1, 2)] if c.probe else []))
    if u == "lin4":
        if op == "LOADX":
            return [("in", "S8", 1, 2)]
        return [("in", f"S10.{k}", 1, 2) for k in range(g.P)] + [("out", "S11", 1, 2)]
    if u == "w_rd":
        return [("read", "weights"), ("out", f"S10.{c.inst}", 1, 2)]
    if u == "d_rscale":
        return [("in", "S11", 1, 2), ("in", "S9", 1, 1), ("out", DEST_OUT[c.arg["dest"]], 1, 2)]
    if u == "d_rope":
        return [("in", "S12", 1, 2), ("in", "S37", 1, 2), ("out", "S16", 1, 2)]
    if u == "d_qkv":
        steps = [("in", "S16", 1, 2), ("in", "S40", 1, 2)]
        steps += [("out", f"S17.{j}", 1, 6, j) for j in range(KV)]
        steps += [("in", f"S18.{j}", 1, 1) for j in range(KV)]
        for j in range(KV):
            steps += [("out", f"S22.{j % E}", 1, 2, j), ("out", "S28", 1, 1)]
            if c.probe:
                steps.append(("out", "S31", 1, 2))
        return steps
    if u == "kv_app":
        j = c.inst
        return [("in", f"S17.{j}", 1, 6), ("write", "kv"), ("out", f"S18.{j}", 1, 1)]
    if u == "d_anorm":
        steps = []
        for j in range(KV):
            steps += [("in", f"S27.{j % E}", 1, 2), ("in", "S28", 1, 1)]
        return steps + [("out", "S6", 1, 2)]
    if u == "d_swiglu":
        return [("in", "S14", 1, 2), ("out", "S7", 1, 2)]
    if u == "d_had":
        return [("in", "S7", 1, 2), ("out", "S38", 1, 2)]
    if u == "d_argmax":
        return [("in", "S15", 1, 2), ("out", "S32", 1, 1)]
    if u == "d_probe":
        src = {"TOKIN": ("S33", 1, 1), "BLOCK_IN": ("S29", 1, 2), "TAP": ("S30", 1, 2),
               "QCODES": ("S31", KV, 2), "TOKEN": ("S32", 1, 1)}[op]
        n_wr = KV if op == "QCODES" else 1           # QCODES: one write a frame
        s_in = ("in", src[0], 1, src[2])
        hdr, dat = ("out", "S43.1", 1, 2, c.seq, "wr"), ("out", "S43.1", 1, 2, c.seq, "wd")
        # 3.10: a write client sends its header only once it holds the whole frame, the data
        # at once after it (planted early_header: the header before the frame is read)
        one = [hdr, s_in, dat] if g.early_header else [s_in, hdr, dat]
        return (one + [("in", "S44.1", 1, 2)]) * n_wr + [("write", "dump")]
    raise KeyError(f"no plan for {u} {op}")


# .. the run ..................................................................................


@dataclass
class Result:
    finished: bool
    blocked: list[str]
    leftover: dict[str, int]
    status: tuple | None            # (code, unit id, phase, layer, step) or None
    writes: list[tuple]
    tainted_writes: list[tuple]
    engine_frames: list[int]
    void_cmds: int = 0

    @property
    def ok(self) -> bool:
        return self.finished and not self.blocked and not self.leftover


class _Sim:
    def __init__(self, g: Graph, rule: str, faults: tuple[Fault, ...], early_token: bool,
                 late: tuple[str, ...] = ()):
        self.g, self.rule, self.early, self.late = g, rule, early_token, set(late)
        self.faults = faults
        self.q: dict[str, list[Frame]] = {}
        self.procs: dict[str, object] = {}
        self.waiting: dict[str, object] = {}
        self.done_procs: set[str] = set()
        self.writes: list[tuple] = []
        self.tainted: list[tuple] = []
        self.engine_frames = [0] * g.E
        self.void_cmds = 0
        self.status = None
        self.state: dict[str, bool] = {}
        self.nburst = [0] * g.N_KV
        self.napp = [0] * g.N_KV
        self.nread = [0] * g.N_KV
        self.kv_status = [0] * g.N_KV
        self.state_taint: dict[str, bool] = {}

    # streams
    def push(self, s: str, f: Frame) -> None:
        self.q.setdefault(s, []).append(f)

    def avail(self, s: str) -> bool:
        return bool(self.q.get(s))

    def pop(self, s: str) -> Frame:
        return self.q[s].pop(0)

    def fault(self, where: str, n: int, inst: int = 0) -> Fault | None:
        for f in self.faults:
            if f.where == where and f.n == n and (where in ("cmd", "spurious") or f.inst == inst):
                return f
        return None

    # .. processes (generators that yield the stream they wait on, or a predicate) .......

    def unit(self, name: str):
        """A commanded unit instance: executes its commands in order."""
        while True:
            yield f"cmd:{name}"
            c: Cmd = self.pop(f"cmd:{name}")
            if c.op == "END":
                if c.unit == "kv_app":
                    self.push(f"S19.{c.inst}", Frame(end=True, words=1))
                for m, cl in SB_CLIENTS.items():         # the small-buffer masters' clients
                    if c.unit in cl:
                        self.push(f"{SB_STREAMS[m][0]}.{cl.index(c.unit)}", Frame(eoc=True))
                if c.unit != "w_rd":
                    self.push(f"done:{name}", Frame(ident=("END", c.unit, 0)))
                return
            yield from self.execute(name, c)

    def execute(self, name: str, c: Cmd):
        """One command by the error path's rules (module docstring). An acknowledgement
        (S18) with a nonzero status makes ``d_qkv`` stub its later outputs but does not set
        its status: the appender reports its own (so a refused append is recorded as the
        appender's, not as ``d_qkv``'s 8)."""
        g, stop = self.g, self.rule == "stop"
        f = self.fault("cmd", c.seq)
        injected = f.code if f else 0
        detected = taint = zero_in = ack_stub = False
        status = None
        ident = (c.unit, c.inst, c.op, c.phase, c.step, c.layer)
        port = c.inst if c.unit == "kv_app" else -1
        # state a command reads (3.9 as revised: a refused load leaves it invalid)
        # state is invalid after reset until a good load (3.9 point 4): a RUN before any
        # LOADX, an EMIT or ADD before any LOAD answers 8
        if (c.unit, c.op) in (("lin4", "RUN"), ("d_state", "EMIT"), ("d_state", "ADD")) \
                and not self.state.get(name, False):
            detected = True
        if (c.unit, c.op) in (("lin4", "RUN"), ("d_state", "EMIT"), ("d_state", "ADD")):
            taint = self.state_taint.get(name, False)     # bookkeeping through the state

        def status_now():
            conds = [injected] if injected else []
            if detected:
                conds.append(8)
            return min(conds, key=PRECEDENCE.index) if conds else 0

        no_rsp = 0                                        # responses of requests not sent
        for st in plan(g, c):
            if st[0] == "in" and no_rsp and st[1].split(".")[0] in ("S42", "S44"):
                no_rsp -= 1                               # a request not sent: no response
                continue
            if st[0] == "in":
                _, s, n, words = st
                for _ in range(n):
                    yield s
                    fr = self.pop(s)
                    zero_in |= fr.kind == ZERO
                    if fr.kind == STUB and s.startswith("S18."):
                        ack_stub = True                   # the appender reports its status
                    elif fr.kind == STUB:                 # framed, or a one-word stub bit
                        detected = True
                    elif fr.tainted:
                        taint = True
                    if fr.den0 and c.unit == "d_anorm":
                        injected = injected or 6          # den = 0: status 6 (K1, item 2)
                    if fr.bad and s.split(".")[0] in ("S42", "S44"):
                        injected = injected or 9          # the small-buffer master refused
                continue
            if st[0] == "write" and c.unit == "kv_app" and status in (None, 0):
                na = self.napp[c.inst]
                self.napp[c.inst] += 1
                if self.fault("kvwrite", na, c.inst):     # the token's page passes kv_bytes
                    injected = injected or 5
            if status is None or status == 0:             # fixed once nonzero (3.9)
                status = status_now()
            quiet = c.void or status != 0 or ack_stub
            if st[0] == "out" and st[1].split(".")[0] in ("S41", "S43") and quiet:
                if st[-1] != "wd":    # one response a request (a write: header and data)
                    no_rsp += 1       # 3.10: a client that is not going to work sends no
                continue              # request (its own 7 or 8, a void command): no memory
            if st[0] == "out":
                s, n, words = st[1:4]
                pj = st[4] if len(st) > 4 else port
                wr = st[-1] == "wr" if len(st) > 5 else False
                for _ in range(n):
                    if wr:                          # a write request's header
                        fr = Frame(DATA, 1, False, ident, port=pj, wr=True)
                    elif quiet and not stop:        # a streaming task's stub keeps its
                        fr = Frame(STUB, words, True, ident, port=pj,   # words, marked last
                                   full=c.unit in STREAMING)
                    elif quiet and stop:
                        fr = Frame(ZERO, words, True, ident, port=pj)   # zero-filled
                    else:
                        fr = Frame(DATA, words, taint, ident, port=pj)
                    self.push(s, fr)
            elif st[0] == "write":
                if quiet and not stop:
                    continue                               # B2: no side effect
                if c.unit == "kv_app":
                    bursts = 3
                    w = ("kv", c.inst, c.step, c.layer)
                    if quiet or zero_in:                   # a zero word: page_addr 0, slot 0
                        w = ("kv", c.inst, "byte 0")
                    for b in range(bursts):
                        self.push(f"S19.{c.inst}", Frame(DATA, 2, quiet or taint, w + (b,)))
                    for _ in range(bursts):
                        yield f"S21.{c.inst}"
                        if self.pop(f"S21.{c.inst}").bad:
                            injected = injected or 5           # a refused burst: status 5
                else:
                    self.record(("dump", c.op, PHASE[c.phase], c.step, c.layer,
                                 c.arg.get("site")), quiet or taint)
        if status is None or status == 0:
            status = status_now()
        if (c.unit, c.op) in (("lin4", "LOADX"), ("d_state", "LOAD"), ("d_state", "ADD")):
            # what the hardware can see: its own status and the VOID flag (taint is the
            # model's bookkeeping, invisible to a unit)
            self.state[name] = not (c.void or status)
            self.state_taint[name] = taint
        elif (c.unit, c.op) == ("lin4", "RUN"):
            self.state[name] = False                       # a RUN consumes the vector
        if c.void:
            status = 0                                     # a void command answers 0
        self.void_cmds += c.void
        if c.unit != "w_rd":                               # w_rd answers no token
            self.push(f"done:{name}", Frame(ident=("DONE", c.seq, status)))
            if self.fault("spurious", c.seq):              # a defect: a second token
                self.push(f"done:{name}", Frame(ident=("DONE", c.seq, 0)))

    def record(self, w: tuple, tainted: bool) -> None:
        self.writes.append(w)
        if tainted:
            self.tainted.append(w)

    def engine(self, e: int):
        """``attn[e]``: exactly ``cfg_frames`` frames (C13), then the end-of-call word."""
        g = self.g
        req = 0
        for n in range(g.frames_per_engine):
            yield f"S22.{e}"
            fr = self.pop(f"S22.{e}")
            self.engine_frames[e] += 1
            if fr.kind == STUB:                            # adapter: one zero word, last
                self.push(f"S27.{e}", Frame(STUB, 2, True))
                continue
            taint = fr.tainted
            asked = [REQ_BEATS[r % len(REQ_BEATS)] for r in range(g.R)]
            for r in range(g.R):
                bad = self.fault("rmux", req, e) is not None
                self.push(f"S23.{e}", Frame(DATA, 2, False, port=fr.port, bad=bad,
                                            beats=asked[r]))
                req += 1
            for r in range(g.R):                           # the unit routes by count:
                for b in range(asked[r]):                  # exactly `beats` beats, last
                    yield f"S24.{e}"                       # on the final one
                    rb = self.pop(f"S24.{e}")
                    assert rb.last == (b == asked[r] - 1), "a response of the wrong length"
                    taint |= rb.tainted
            den0 = self.fault("engine", n, e) is not None
            self.push(f"S27.{e}", Frame(DATA, 2, taint, den0=den0))
        self.push(f"S23.{e}", Frame(eoc=True))

    def rmux_req(self, e: int):
        g = self.g
        while True:
            yield f"S23.{e}"
            fr = self.pop(f"S23.{e}")
            if fr.eoc:
                for j in range(g.N_KV):
                    if j % g.E == e:
                        self.push(f"S25.{j}", Frame(eoc=True))
                self.push(f"rq.{e}", Frame(eoc=True))
                return
            if fr.bad or fr.port % g.E != e or fr.port >= g.N_KV:
                self.push(f"rq.{e}", Frame(bad=True, beats=fr.beats))  # refused
                if self.early and not self.refused9[e]:
                    self.push(f"S34.{e}", Frame(ident=("EARLY", 9)))
                self.refused9[e] = True
                continue
            self.push(f"S25.{fr.port}", Frame(port=fr.port, beats=fr.beats))
            self.push(f"rq.{e}", Frame(port=fr.port, beats=fr.beats))

    def sb_mux(self, m: str):
        """``sb_rd`` / ``sb_rw``: one master for its three clients (contract 2.1, 3.9 as
        revised 2026-11-28): one whole request at a time, round-robin over the clients with
        a request ready, each answered in its order; a client that will not work sends no
        request (3.10, as built in dk-mem), so a stub never reaches the master (its
        branch below is a backstop); a refused request (``Fault("sbmux", n =
        the client command's seq, inst = 0 for sb_rd, 1 for sb_rw)``) is answered whole with
        the refusal (status 9 at the client); it ends when all three clients have sent their
        end of call."""
        rq, rs = SB_STREAMS[m]
        inst = 0 if m == "sb_rd" else 1
        ended, nxt = set(), 0
        while len(ended) < 3:
            yield lambda: any(self.avail(f"{rq}.{c}") for c in range(3) if c not in ended)
            c = next(k % 3 for k in range(nxt, nxt + 3)
                     if k % 3 not in ended and self.avail(f"{rq}.{k % 3}"))
            nxt = c + 1
            fr = self.pop(f"{rq}.{c}")
            if fr.eoc:
                ended.add(c)
                continue
            if fr.kind == STUB:
                self.push(f"{rs}.{c}", Frame(STUB, 2, True))
                continue
            if fr.wr:                    # a write: the master serves no one else until its
                yield f"{rq}.{c}"        # data have come (3.10, the write race)
                self.pop(f"{rq}.{c}")
            refused = any(f.where == "sbmux" and f.inst == inst and f.n == fr.port
                          for f in self.faults)
            self.push(f"{rs}.{c}", Frame(ZERO if refused else DATA, 2, refused, bad=refused))

    def rmux_rsp(self, e: int):
        while True:
            yield f"rq.{e}"
            o = self.pop(f"rq.{e}")
            if o.eoc:                          # S34: attn_rmux's three counters (3.9)
                for _ in range(3):
                    self.push(f"S34.{e}", Frame(ident=("END", "attn_rmux",
                                                       9 if self.refused9[e] else 0)))
                return
            if o.bad:                          # exactly `beats` zero-valued beats, last on
                for b in range(o.beats):           # the final one (never an empty answer)
                    self.push(f"S24.{e}", Frame(ZERO, 2, True, last=b == o.beats - 1))
                continue
            for _ in range(o.beats):
                yield f"S26.{o.port}"
                self.push(f"S24.{e}", self.pop(f"S26.{o.port}"))

    def kv_write(self, j: int):
        while True:
            yield f"S19.{j}"
            fr = self.pop(f"S19.{j}")
            if fr.end:
                self.kv_end[j][0] = True
                return
            nb = self.nburst[j]
            self.nburst[j] += 1
            if self.fault("kvburst", nb, j):          # backstop refusal: SLVERR
                self.push(f"S21.{j}", Frame(words=1, bad=True))
                continue
            self.record(fr.ident, fr.tainted)
            self.push(f"S21.{j}", Frame(words=1))

    def kv_read(self, j: int):
        while True:
            yield f"S25.{j}"
            fr = self.pop(f"S25.{j}")
            if fr.eoc:
                self.kv_end[j][1] = True
                return
            nr = self.nread[j]
            self.nread[j] += 1
            refused = self.fault("kvmem", nr, j) is not None
            if refused:
                self.kv_status[j] = self.kv_status[j] or 7     # in its END token only
            for b in range(fr.beats):
                self.push(f"S26.{j}", Frame(ZERO if refused else DATA, 2, refused, port=j,
                                            last=b == fr.beats - 1))

    def kv_done(self, j: int):
        while not all(self.kv_end[j]):
            yield lambda: all(self.kv_end[j])
        for _ in range(5):                 # S35: kv_mem's five counters (3.9)
            self.push(f"S35.{j}", Frame(ident=("END", "kv_mem", self.kv_status[j])))

    def seq(self):
        """``dk_seq``: phases in order, the done tokens of each, the refusal rule, END."""
        g = self.g
        inst = instances(g)
        names = [f"{u}[{i}]" for u, n in inst.items() for i in range(n)]
        first = None
        sched = schedule(g)
        if any(f.where == "scalars" for f in self.faults) or scalar_refusals(g):
            first = (1, 0, 0, 0, 0)
            if self.rule == "void":                       # DRAIN the engines (3.9)
                n = g.frames_per_engine
                for u in ("d_qkv", "d_anorm"):
                    self.push(f"cmd:{u}[0]", Cmd(u, 0, "DRAIN", "END", 0, 0, {"frames": n}))
                for u in ("d_qkv", "d_anorm"):
                    yield f"done:{u}[0]"
                    self.pop(f"done:{u}[0]")
            sched = []
        void = False
        for ph, s, l, cmds in sched:
            if first and self.rule == "stop":
                break
            for c in cmds:
                c.void = void
                self.push(f"cmd:{c.name}", c)
            toks = []
            for c in cmds:
                if c.unit == "w_rd":
                    continue
                yield f"done:{c.name}"
                toks.append((c, self.pop(f"done:{c.name}").ident[2]))
            bad = [(c, st) for c, st in toks if st]
            for n in names:                                # a token nothing owes: 4
                while self.avail(f"done:{n}"):
                    self.pop(f"done:{n}")
                    if first is None and not bad:
                        first = (4, UNIT_ID[n.split("[")[0]], PHASE[ph], l, s)
            early = []
            for e in range(g.E):                           # attn_rmux's early token (9)
                while self.avail(f"S34.{e}") and self.q[f"S34.{e}"][0].ident[0] == "EARLY":
                    self.pop(f"S34.{e}")
                    early.append(e)
            if first is None and bad:
                # the first-issued command with a nonzero code: commands go out in
                # dataflow order, so in a one-fault call it is the root (a consumer's 8
                # answers a producer issued before it); of two independent faults in one
                # phase, the earlier-issued (a review)
                c, st = min(bad, key=lambda x: x[0].seq)
                first = (st, UNIT_ID[c.unit], PHASE[ph], l, s)
            elif first is None and early:
                first = (9, UNIT_ID["attn_rmux"], PHASE[ph], l, s)
            if first is not None:
                void = True
        for n in names:
            self.push(f"cmd:{n}", Cmd(n.split("[")[0], int(n[:-1].split("[")[1]), "END",
                                      "END", 0, 0))
        for n in names:
            if n.startswith("w_rd"):
                continue
            yield f"done:{n}"
            self.pop(f"done:{n}")
        for e in range(g.E):
            got = 0
            while got < 3:
                yield f"S34.{e}"
                t = self.pop(f"S34.{e}")
                if t.ident[0] == "END":
                    got += 1
                    if first is None and t.ident[2]:
                        first = (9, UNIT_ID["attn_rmux"], PHASE["END"], 0, 0)
        for j in range(g.N_KV):
            for _ in range(5):
                yield f"S35.{j}"
                t = self.pop(f"S35.{j}")
                if first is None and t.ident[2]:
                    first = (t.ident[2], UNIT_ID["kv_mem"], PHASE["END"], 0, 0)
        # the status block, written through sb_rw (its client 2), then dk_seq's end of call
        self.push("S43.2", Frame(DATA, 1, False, port=-1, wr=True))   # held: header, data
        self.push("S43.2", Frame(DATA, 2, False, port=-1))
        yield "S44.2"
        if self.pop("S44.2").bad and first is None:
            first = (9, UNIT_ID["sb_rw"], PHASE["END"], 0, 0)
        self.push("S43.2", Frame(eoc=True))
        self.status = first

    # .. scheduler ...............................................................................

    def run(self) -> Result:
        g = self.g
        self.refused9 = [False] * g.E
        self.kv_end = [[False, False] for _ in range(g.N_KV)]
        procs = {"dk_seq": self.seq()}
        for u, n in instances(g).items():
            for i in range(n):
                procs[f"{u}[{i}]"] = self.unit(f"{u}[{i}]")
        for e in range(g.E):
            procs[f"attn[{e}]"] = self.engine(e)
            procs[f"attn_rmux[{e}].req"] = self.rmux_req(e)
            procs[f"attn_rmux[{e}].rsp"] = self.rmux_rsp(e)
        for m in SB_CLIENTS:
            procs[m] = self.sb_mux(m)
        for j in range(g.N_KV):
            procs[f"kv_mem[{j}].w"] = self.kv_write(j)
            procs[f"kv_mem[{j}].r"] = self.kv_read(j)
            procs[f"kv_mem[{j}].end"] = self.kv_done(j)
        wait: dict[str, object] = {}
        for k, p in procs.items():
            try:
                wait[k] = next(p)
            except StopIteration:
                self.done_procs.add(k)
        def sweep(keys) -> bool:
            progress = False
            for k in keys:
                if k not in wait:
                    continue
                w = wait[k]
                ready = w() if callable(w) else self.avail(w)
                while ready:
                    progress = True
                    try:
                        w = wait[k] = procs[k].send(None)
                    except StopIteration:
                        del wait[k]
                        self.done_procs.add(k)
                        break
                    ready = w() if callable(w) else self.avail(w)
            return progress

        # a late process runs only when every other one is blocked: a slow unit, a legal
        # timing of the hardware the unbounded, in-order sweep would not otherwise take
        while sweep([k for k in list(wait) if k not in self.late]) or \
                sweep([k for k in list(wait) if k in self.late]):
            pass
        leftover = {s: len(v) for s, v in self.q.items() if v}
        return Result("dk_seq" in self.done_procs, sorted(wait), leftover,
                      self.status if "dk_seq" in self.done_procs else None,
                      self.writes, self.tainted, self.engine_frames, self.void_cmds)


def run(g: Graph, faults: tuple[Fault, ...] = (), *, rule: str = "void",
        early_token: bool = True, late: tuple[str, ...] = ()) -> Result:
    """One call of graph ``g`` under ``rule`` (``"void"`` or ``"stop"``) with ``faults``.
    ``early_token``: ``attn_rmux`` sends its status-9 token at the refusal, not only at END
    (3.9 as revised; ``False`` shows why it must). ``late``: processes (``"r_rd[0]"``) that
    run only when every other one is blocked (a slow unit: another legal timing)."""
    if rule not in ("void", "stop"):
        raise ValueError(rule)
    return _Sim(g, rule, tuple(faults), early_token, late).run()


def problems(g: Graph, faults: tuple[Fault, ...] = (), *, rule: str = "void",
             early_token: bool = True, clean: Result | None = None) -> list[str]:
    """What is wrong with a call: a hang, a FIFO left holding frames, an engine short of
    ``cfg_frames``, a memory write a clean call does not make or one carrying data computed
    from a refusal, a status word that is not the first refusal's. Empty: the call is good."""
    r = run(g, faults, rule=rule, early_token=early_token)
    if clean is None:
        clean = run(g, (), rule=rule)
    out = []
    if not r.finished:
        out.append("hang: dk_seq never returns")
    if r.blocked:
        out.append("blocked: " + ", ".join(r.blocked))
    if r.leftover:
        out.append("not drained: " + ", ".join(f"{s} {n}" for s, n in sorted(r.leftover.items())))
    short = [e for e, n in enumerate(r.engine_frames) if n != g.frames_per_engine]
    if short:
        out.append(f"engines short of cfg_frames: {short}")
    extra = [w for w in r.writes if w not in set(clean.writes)]
    if extra:
        out.append(f"memory writes a clean call does not make: {extra[:3]}")
    bad_w = [w for w in r.tainted_writes
             if not (w[0] == "dump" and r.status and (w[2], w[4], w[3]) == r.status[2:5])]
    if bad_w:
        out.append(f"memory writes of refused data: {bad_w[:3]}")
    if r.finished:
        want = expected_status(g, faults)
        if r.status != want:
            out.append(f"status {r.status}, expected {want}")
    return out


def expected_status(g: Graph, faults: tuple[Fault, ...]) -> tuple | None:
    """The first refusal's status word fields, from the faults and the schedule alone (a
    second reading of the sequencer's record rule)."""
    if any(f.where == "scalars" for f in faults) or scalar_refusals(g):
        return (1, 0, 0, 0, 0)
    sched = schedule(g)
    cmds = [(ph, s, l, c) for ph, s, l, cs in sched for c in cs]
    best = None
    for f in faults:
        if f.where == "cmd":
            ph, s, l, c = cmds[f.n]
            key = (sched.index(next(x for x in sched if c in x[3])), c.seq)
            code = f.code
            cand = (key, (code, UNIT_ID[c.unit], PHASE[ph], l, s))
        elif f.where in ("engine", "rmux"):
            k = engine_phase(g, f)
            if k is None:
                continue
            idx, ph, s, l, unit, code = k
            cand = (idx, (code, UNIT_ID[unit], PHASE[ph], l, s))
        elif f.where == "sbmux":            # the small-buffer master refuses command n's request
            ph, s_, l_, c = cmds[f.n]
            key = (sched.index(next(x for x in sched if c in x[3])), c.seq)
            cand = (key, (9, UNIT_ID[c.unit], PHASE[ph], l_, s_))
        elif f.where == "kvwrite":         # kv_app[inst]'s n-th append (one per step, layer)
            apps = [(i, c) for i, (ph, s_, l_, cs) in enumerate(sched) for c in cs
                    if c.unit == "kv_app" and c.inst == f.inst and c.op == "APPEND"]
            if f.n >= len(apps):
                continue
            i, c = apps[f.n]
            cand = ((i, c.seq), (5, UNIT_ID["kv_app"], PHASE["ATTN"], c.layer, c.step))
        else:
            continue
        if best is None or cand[0] < best[0]:
            best = cand
    return best[1] if best else None


def engine_phase(g: Graph, f: Fault):
    """Where an engine or request fault is reported: ``(order key, phase, step, layer,
    unit, code)``. Engine ``e``'s frame ``n`` is frame ``j`` of an ATTN phase."""
    per = [(s, l, j) for s in range(g.n_steps) for l in range(g.L) for j in range(g.N_KV)
           if j % g.E == f.inst]
    n = f.n if f.where == "engine" else f.n // g.R
    if n >= len(per):
        return None
    s, l, j = per[n]
    sched = schedule(g)
    idx = next(i for i, x in enumerate(sched) if x[0] == "ATTN" and x[1] == s and x[2] == l)
    if f.where == "engine":
        an = next(c for c in sched[idx][3] if c.unit == "d_anorm")
        return ((idx, an.seq), "ATTN", s, l, "d_anorm", 6)
    return ((idx, 10 ** 9), "ATTN", s, l, "attn_rmux", 9)


def pack_status(st: tuple | None) -> int:
    """`stat` word 1 (3.9) from ``(code, unit, phase, layer, step)``: ``[7:0]`` code,
    ``[15:8]`` unit, ``[23:16]`` layer, ``[31:24]`` phase, ``[63:32]`` step; 0 if none."""
    if not st:
        return 0
    code, unit, phase, layer, step = st
    return code | unit << 8 | layer << 16 | phase << 24 | step << 32


def commands(g: Graph) -> list[Cmd]:
    return [c for _, _, _, cs in schedule(g) for c in cs]


__all__ = ["Cmd", "DATA", "Fault", "Frame", "Graph", "PHASE", "PRECEDENCE", "Result", "STUB",
           "UNIT_ID", "ZERO", "commands", "expected_status", "instances", "pack_status", "plan",
           "problems",
           "run", "schedule"]
