"""Golden model of the on-card call sequencer (``rtl/op_seq*.sv``, opt-in:
``asp deploy build --sequencer``) and of the configuration hash ``rtl/op_cfg_hash.sv``.

The sequencer replays the host's call protocol from a program in on-chip RAM. It never
reads model data: its only variables are the token counter ``t`` and four token-indexed
values ``V[i] = init[i] + t * stride[i]`` (64 bits, kept by adding the stride at LOOP).
A CALL record is expanded into exactly the register words the runtime writes for that
call (``csr.call_registers`` and ``engines.table_registers``, the functions the card
backend calls), of which only the words that differ from the last value written are
written (the runtime's register shadow, ``runtime/card.py``), then START; the call is
waited for and checked as the host checks it (the call count advanced by one and busy low,
FEED_IDLE set, RESULT equal to the record's expected bytes) under a watchdog
(the sequencer's design choice: replay recorded calls on the card itself, checked as the
host checks them, rather than drive each call from the host).

**Registers** (the free window 0xE00..0xEFF of the kernel's AXI-Lite map, op_seq_regs):

=============  ======  ===  ==========================================================
CTRL           0xE00   W    bit 0 START a program, bit 1 ABORT (a running call is ended
                            by SOFT_RESET, then the sequencer halts with ABORTED)
STATUS         0xE04   R    [0] busy, [1] halted normally (HALT), [2] halted on an
                            error, [3] a host write to the shell was dropped during the
                            run, [4] a configuration hash was overrun, [11:8] error
                            code, [31:16] program counter (record index)
MAGIC          0xE08   R    0x4F535131 ("OSQ1")
CAPS           0xE0C   R    [4:0] log2 records, [12:8] log2 table entries, [20:16] log2
                            trace entries, [29:24] engines in the kernel's array
N_TOKENS       0xE10   RW   tokens the LOOP record counts to
ENTRY          0xE14   RW   record index LOOP jumps back to
TOKEN          0xE18   R    t
CALLS          0xE1C   R    calls completed in this run
CYCLES         0xE20   R    cycles from START to the halt, low word (0xE24 high)
ERR_INFO       0xE28   R    the value behind the error (STATUS or RESULT read, the PC)
PROG_ADDR      0xE2C   RW   word address into the program store (records from word 0,
                            the operand table from word TABLE_WORD0); +1 per PROG_DATA
PROG_DATA      0xE30   W    one word into the program store
TRACE_ADDR     0xE34   RW   word address into the trace; +1 per TRACE_DATA read
TRACE_DATA     0xE38   R    one trace word
TRACE_COUNT    0xE3C   R    trace entries written in this run
V_INIT[i]      0xE40   RW   V[i] at t = 0, low word at 0xE40 + 8i, high at 0xE44 + 8i
V_STRIDE[i]    0xE60   RW   added to V[i] at each LOOP (low, high as V_INIT)
CFG_HASH       0xE80   R    op_cfg_hash: the hash of the configuration at the last START
HASH_ACC       0xE84   R    op_cfg_hash: the hash chained over every START since reset
HASH_COUNT     0xE88   R    op_cfg_hash: STARTs hashed since reset
=============  ======  ===  ==========================================================

Writes to N_TOKENS .. V_STRIDE are dropped while a program runs.

**Records** (32 bytes, eight little-endian 32-bit words; ``encode`` / ``decode``):

- CALL: w0 ``[3:0]`` = 1, ``[7:4]`` unit index, ``[8]`` engine-table block present,
  ``[12]`` cfg_user + V[``[14:13]``], ``[16]`` output base + V[``[18:17]``], ``[20]``
  stream (entry 0) base + V[``[22:21]``], ``[29:24]`` watchdog log2 cycles (0: none);
  w1 frames; w2 frame bytes; w3 cfg_user; w4 ``[11:0]`` output entry, ``[27:16]``
  operand entry 0; w5 entries 1 and 2; w6 entry 3 and ``[27:16]`` the first of the
  engine block's N x 3 entries; w7 expected RESULT bytes. Entry index 0xFFF: empty
  (base 0, bytes 0).
- WRITE: w0 = 2 (``[12]``, ``[14:13]``: value + V), w1 register offset, w2 value. A
  WRITE to a protected register (:func:`protected`: the shell's CTRL and SOFT_RESET, the
  sequencer's own window 0xE00..0xEFF, by the word the bus sees) halts with ERR_PROT
  before anything is written: CTRL would start a call the waiter then takes for the next
  CALL's (on the card a program halted "done, no error" with wrong outputs), SOFT_RESET
  ends whatever runs, and the window's CTRL can ABORT the run (package SQ4).
- LOOP: w0 = 3: ``t += 1``, ``V[i] += stride[i]``, jump to ENTRY while ``t < N_TOKENS``.
- HALT: w0 = 4.

**Operand table**: 16-byte entries (base low, base high, bytes, 0) from word
:func:`table_word0`. **Trace**: one 4-word entry per call (:func:`trace_entry`).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import csr

# ── parameters (the generated header seq_params.svh, :func:`header_text`) ─────────────────
PARAMS: dict[str, int] = {
    "SEQ_REC_AW": 9,  # log2 records in the program store (512 records, 16 KiB)
    "SEQ_TAB_AW": 10,  # log2 operand-table entries (1024 entries, 16 KiB)
    "SEQ_TRACE_AW": 9,  # log2 trace entries (512, 8 KiB; the trace wraps)
    "SEQ_BASE": 0xE00,  # the sequencer's register window, 0xE00..0xEFF
    "SEQ_END": 0xF00,
}
REC_WORDS, ENTRY_WORDS, TRACE_WORDS = 8, 4, 4  # 32-bit words per record / entry / trace
WATCHDOG_MAX = 39  # largest watchdog log2: op_seq_wait's 40-bit counter
MAGIC_VALUE = 0x4F535131  # "OSQ1"
NONE = 0xFFF  # an empty operand-table entry index: (base 0, bytes 0)
N_V = 4  # token-indexed values V[0..3]
MASK32, MASK64 = (1 << 32) - 1, (1 << 64) - 1

# registers (byte offsets)
CTRL, STATUS, MAGIC, CAPS = 0xE00, 0xE04, 0xE08, 0xE0C
N_TOKENS, ENTRY, TOKEN, CALLS = 0xE10, 0xE14, 0xE18, 0xE1C
CYCLES, ERR_INFO = 0xE20, 0xE28
PROG_ADDR, PROG_DATA, TRACE_ADDR, TRACE_DATA, TRACE_COUNT = 0xE2C, 0xE30, 0xE34, 0xE38, 0xE3C
V_INIT, V_STRIDE = 0xE40, 0xE60
CFG_HASH, HASH_ACC, HASH_COUNT = 0xE80, 0xE84, 0xE88
START, ABORT = 1, 2  # CTRL bits
BUSY, DONE, ERROR, HOST_DROP, OVERRUN = 1, 2, 4, 8, 16  # STATUS bits
CODE_SHIFT, PC_SHIFT = 8, 16

# opcodes and halt codes
OP_CALL, OP_WRITE, OP_LOOP, OP_HALT = 1, 2, 3, 4
OPS = {OP_CALL: "CALL", OP_WRITE: "WRITE", OP_LOOP: "LOOP", OP_HALT: "HALT"}
ERR_NONE, ERR_OP, ERR_UNIT, ERR_INDEX, ERR_CALLS, ERR_RESULT = 0, 1, 2, 3, 4, 5
ERR_FEED, ERR_WATCHDOG, ERR_AXI, ERR_HOST, ERR_ABORT, ERR_PC = 6, 7, 8, 9, 10, 11
ERR_BUSY, ERR_START, ERR_PROT = 12, 13, 14
ERRORS = {ERR_NONE: "none", ERR_OP: "bad opcode", ERR_UNIT: "unit index out of range",
          ERR_INDEX: "operand-table index out of range",
          ERR_CALLS: "call count did not advance by one", ERR_RESULT: "RESULT differs "
          "from the expected bytes", ERR_FEED: "FEED_IDLE low (input left unread)",
          ERR_WATCHDOG: "watchdog", ERR_AXI: "AXI-Lite error response",
          ERR_HOST: "host write to the shell during the run", ERR_ABORT: "aborted",
          ERR_PC: "program counter past the program store",
          ERR_BUSY: "the shell was busy at the program's start (a call still running)",
          ERR_START: "START not taken (the shell was busy)",
          ERR_PROT: "WRITE to a protected register (CTRL, SOFT_RESET, the sequencer's "
          "window)"}
AXIL_ADDR_W = 12  # the kernel's AXI-Lite address bits (model/config.py AXIL_ADDR_W)


def params(overrides: dict[str, int] | None = None) -> dict[str, int]:
    p = dict(PARAMS)
    bad = sorted(set(overrides or {}) - set(PARAMS))
    if bad:
        raise ValueError(f"unknown sequencer parameters {bad} (known: {sorted(PARAMS)})")
    p.update(overrides or {})
    if p["SEQ_TAB_AW"] > 12:
        raise ValueError("SEQ_TAB_AW <= 12: record fields hold 12-bit entry indices "
                         "(0xFFF is the empty entry)")
    return p


def table_word0(p: dict[str, int] | None = None) -> int:
    """Word address of the operand table in the program store (after the records)."""
    return REC_WORDS << params(p)["SEQ_REC_AW"]


def caps(p: dict[str, int], n_eng: int) -> int:
    return (p["SEQ_REC_AW"] | (p["SEQ_TAB_AW"] << 8) | (p["SEQ_TRACE_AW"] << 16)
            | (n_eng << 24))


def header_text(p: dict[str, int]) -> str:
    keys = ("SEQ_REC_AW", "SEQ_TAB_AW", "SEQ_TRACE_AW")
    lines = ["// GENERATED by agentsparse.harness.operator.model.seq; never edit by hand.",
             "`ifndef SEQ_PARAMS_SVH", "`define SEQ_PARAMS_SVH"]
    lines += [f"`define {k} {p[k]}" for k in keys]
    lines += [f"`define SEQ_BASE 12'h{p['SEQ_BASE']:03X}",
              f"`define SEQ_END 13'h{p['SEQ_END']:04X}", "`endif", ""]
    return "\n".join(lines)


def protected(offset: int, p: dict[str, int] | None = None,
              addr_w: int = AXIL_ADDR_W) -> bool:
    """Whether a WRITE record to byte ``offset`` halts with ERR_PROT (op_seq_issue): the
    word the bus sees (the offset's low ``addr_w`` bits, word aligned: op_csr and
    op_soft_reset decode words) is the shell's CTRL or SOFT_RESET, or lies in the
    sequencer's window."""
    q = params(p)
    a = (int(offset) & ((1 << addr_w) - 1)) & ~3
    return a in (csr.CTRL, csr.SOFT_RESET) or q["SEQ_BASE"] <= a < q["SEQ_END"]


# ── records ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Record:
    """One program record (:mod:`module docstring <agentsparse.harness.operator.model.seq>`).
    ``bind``: ``{"user" | "out" | "stream": i}`` (that value + V[i]); WRITE uses
    ``"value"``. ``opnds``: four operand-table indices (``NONE``: an empty entry)."""

    op: int
    unit: int = 0
    frames: int = 0
    frame_bytes: int = 0
    cfg_user: int = 0
    out: int = NONE
    opnds: tuple[int, int, int, int] = (NONE, NONE, NONE, NONE)
    eng: int | None = None  # first entry of the engine block (N x 3), or None
    expected: int = 0
    watchdog: int = 0  # log2 cycles; 0: none
    bind: dict[str, int] = field(default_factory=dict)
    offset: int = 0  # WRITE
    value: int = 0  # WRITE


def _bind_bits(bind: dict[str, int], keys: Sequence[tuple[str, int]]) -> int:
    w = 0
    for name, lsb in keys:
        if name in bind:
            i = int(bind[name])
            if not 0 <= i < N_V:
                raise ValueError(f"bind {name}: V[{i}], V has {N_V} entries")
            w |= (1 | (i << 1)) << lsb
    return w


BIND_CALL = (("user", 12), ("out", 16), ("stream", 20))
BIND_WRITE = (("value", 12),)


def encode(rec: Record) -> list[int]:
    """The record's eight words."""
    if rec.op == OP_CALL:
        for i in (rec.out, *rec.opnds, NONE if rec.eng is None else rec.eng):
            if not 0 <= i <= NONE:
                raise ValueError(f"operand-table index {i} does not fit 12 bits")
        if not 0 <= rec.unit < 16 or not 0 <= rec.watchdog < 64:
            raise ValueError(f"unit {rec.unit} (0..15) or watchdog log2 {rec.watchdog}")
        w0 = (OP_CALL | (rec.unit << 4) | ((rec.eng is not None) << 8)
              | _bind_bits(rec.bind, BIND_CALL) | (rec.watchdog << 24))
        o = rec.opnds
        words = [w0, rec.frames, rec.frame_bytes, rec.cfg_user, rec.out | (o[0] << 16),
                 o[1] | (o[2] << 16), o[3] | ((NONE if rec.eng is None else rec.eng) << 16),
                 rec.expected]
    elif rec.op == OP_WRITE:
        if not 0 <= rec.offset < 1 << AXIL_ADDR_W:
            raise ValueError(f"WRITE offset {rec.offset:#x} is outside the {AXIL_ADDR_W}-bit "
                             "AXI-Lite map (the bus would see an alias)")
        if protected(rec.offset):  # package SQ3: shown in fastsim and on the card
            raise ValueError(
                f"a WRITE to {rec.offset:#05x} (protected: the shell's CTRL or SOFT_RESET, "
                "or the sequencer's window) halts the program with ERR_PROT. A WRITE to CTRL "
                "starts a call the sequencer does not wait for: the next CALL's START finds "
                "the shell busy and is not taken, and the waiter takes the WRITE's call for "
                "its own (ERR_RESULT, or no error at all when the RESULT bytes agree); start "
                "calls with CALL records")
        words = [OP_WRITE | _bind_bits(rec.bind, BIND_WRITE), rec.offset, rec.value,
                 0, 0, 0, 0, 0]
    else:
        words = [rec.op] + [0] * 7
    for v in words:
        if not 0 <= v <= MASK32:
            raise ValueError(f"record word {v} does not fit 32 bits")
    return words


def _unbind(w0: int, keys: Sequence[tuple[str, int]]) -> dict[str, int]:
    return {name: (w0 >> (lsb + 1)) & 3 for name, lsb in keys if (w0 >> lsb) & 1}


def decode(words: Sequence[int]) -> Record:
    w = list(words)
    op = w[0] & 0xF
    if op == OP_CALL:
        return Record(op=op, unit=(w[0] >> 4) & 0xF, frames=w[1], frame_bytes=w[2],
                      cfg_user=w[3], out=w[4] & NONE,
                      opnds=(w[4] >> 16 & NONE, w[5] & NONE, w[5] >> 16 & NONE, w[6] & NONE),
                      eng=None if not (w[0] >> 8) & 1 else w[6] >> 16 & NONE,
                      expected=w[7], watchdog=(w[0] >> 24) & 0x3F,
                      bind=_unbind(w[0], BIND_CALL))
    if op == OP_WRITE:
        return Record(op=op, offset=w[1], value=w[2], bind=_unbind(w[0], BIND_WRITE))
    return Record(op=op)


def table_words(entries: Iterable[tuple[int, int]]) -> list[int]:
    """Operand-table words: per entry base low, base high, bytes, 0."""
    out: list[int] = []
    for base, nbytes in entries:
        out += [base & MASK32, (base >> 32) & MASK32, nbytes & MASK32, 0]
    return out


# ── expansion: a record run in place (op_seq_compare, then op_seq_issue) ──────────
def entry(table: Sequence[tuple[int, int]], idx: int) -> tuple[int, int]:
    """Operand-table entry ``idx`` (NONE: empty); raises IndexError out of range."""
    if idx == NONE:
        return (0, 0)
    if not 0 <= idx < len(table):
        raise IndexError(idx)
    return table[idx]


def call_regs(rec: Record, table: Sequence[tuple[int, int]], v: Sequence[int], n_eng: int,
              n_opnd: int = 4) -> dict[int, int]:
    """Every configuration word of a CALL at token values ``v``: ``csr.call_registers``
    then, with an engine block, ``engines.table_registers`` (the runtime's own functions,
    in their order)."""
    from .. import engines as eng

    def plus(x: int, name: str, width: int) -> int:
        i = rec.bind.get(name)
        return x if i is None else (x + v[i]) & ((1 << width) - 1)

    out_base, out_bytes = entry(table, rec.out)
    ops = [entry(table, i) for i in rec.opnds[:n_opnd]]
    ops[0] = (plus(ops[0][0], "stream", 64), ops[0][1])
    regs = csr.call_registers(unit_index=rec.unit, frames=rec.frames,
                              frame_bytes=rec.frame_bytes,
                              cfg_user=plus(rec.cfg_user, "user", 32),
                              out_base=plus(out_base, "out", 64), out_bytes=out_bytes,
                              operands=ops)
    if rec.eng is not None and n_eng:
        regs.update(eng.table_registers(
            [[entry(table, rec.eng + 3 * k + j) for j in range(3)] for k in range(n_eng)]))
    return regs


def shadow_writes(regs: dict[int, int], shadow: dict[int, int]) -> list[tuple[int, int]]:
    """The words of ``regs`` that differ from ``shadow`` (updated), in ``regs``' order:
    the card runtime's loop (``runtime/card.py::_Card.run``)."""
    out = []
    for off, value in regs.items():
        if shadow.get(off) != value:
            out.append((off, value))
            shadow[off] = value
    return out


def expand(rec: Record, table: Sequence[tuple[int, int]], v: Sequence[int], n_eng: int,
           shadow: dict[int, int], n_opnd: int = 4) -> list[tuple[int, int]]:
    """The register writes one record issues, START included (op_seq_compare then op_seq_issue):
    a CALL's changed words then ``(CTRL, 1)``; a WRITE's one word (the shadow then
    forgets every word: a WRITE may change any of them, so the next CALL writes all)."""
    if rec.op == OP_CALL:
        return shadow_writes(call_regs(rec, table, v, n_eng, n_opnd), shadow) + [(csr.CTRL, 1)]
    if rec.op == OP_WRITE:
        i = rec.bind.get("value")
        value = rec.value if i is None else (rec.value + v[i]) & MASK32
        shadow.clear()
        return [(rec.offset, value)]
    return []


# ── compare ahead: the goldens of op_seq_shadow, op_seq_compare and op_seq_issue ──────────
class Shadow:
    """op_seq_shadow: per configuration word (its index in :func:`config_walk`) the last
    value given to the shell or queued for it, whether it holds one in this run (valid)
    and whether it is still to be written (dirty, with its register offset). The
    expander's register shadow split in two, so that a CALL can be compared while the
    previous call runs and written when it is done (the issue takes the dirty words in
    walk order, the runtime's)."""

    def __init__(self, n_eng: int, n_opnd: int = 4) -> None:
        self.index = {w["off"]: w["sh_idx"] for w in config_walk(n_eng, n_opnd)}
        self.last: dict[int, int] = {}  # sh_idx -> value (valid words)
        self.dirty: dict[int, tuple[int, int]] = {}  # sh_idx -> (offset, value)

    def offer(self, off: int, value: int) -> bool:
        """A configuration word of a compared CALL: queued (True) unless it equals the
        valid word."""
        i = self.index[off]
        if self.last.get(i) == value:
            return False
        self.last[i] = value
        self.dirty[i] = (off, value)
        return True

    def first(self) -> int | None:
        """The lowest dirty index (op_seq_shadow's trailing-zero count), None if none."""
        return min(self.dirty) if self.dirty else None

    def take(self) -> tuple[int, int]:
        """The first dirty word, no longer dirty once written."""
        return self.dirty.pop(min(self.dirty))

    def forget(self) -> None:
        """After a WRITE record: no word is valid (the next CALL writes every word)."""
        self.last.clear()

    def clear(self) -> None:
        """A program's start: nothing valid, nothing queued."""
        self.last.clear()
        self.dirty.clear()


def compare(rec: Record, table: Sequence[tuple[int, int]], v: Sequence[int], n_eng: int,
            shadow: Shadow, n_opnd: int = 4) -> int:
    """op_seq_compare: every configuration word of a CALL (:func:`call_regs`, walk order)
    offered to the shadow; returns the words queued. Raises IndexError on an entry
    index past the table, before any word is offered (BAD_INDEX, nothing queued)."""
    regs = call_regs(rec, table, v, n_eng, n_opnd)
    return sum(shadow.offer(off, value) for off, value in regs.items())


def issue(rec: Record, v: Sequence[int], shadow: Shadow) -> list[tuple[int, int]]:
    """op_seq_issue: the writes of one record. A CALL: its queued words, lowest index
    first, then START; a WRITE: its one word (+ V), then the shadow forgets every word; a
    WRITE to a protected register (:func:`protected`): nothing (the issue answers
    ERR_PROT, the shadow unchanged)."""
    if rec.op == OP_CALL:
        out = []
        while shadow.first() is not None:
            out.append(shadow.take())
        return out + [(csr.CTRL, 1)]
    if rec.op == OP_WRITE:
        if protected(rec.offset):
            return []
        i = rec.bind.get("value")
        value = rec.value if i is None else (rec.value + v[i]) & MASK32
        shadow.forget()
        return [(rec.offset, value)]
    return []


WALK_KINDS = ("unit", "frames", "frame_bytes", "user", "out_lo", "out_hi", "out_bytes",
              "stream_lo", "stream_hi", "table")


def config_walk(n_eng: int, n_opnd: int = 4) -> list[dict[str, Any]]:
    """The configuration words of a CALL in op_seq_walk's order (golden of op_seq_walk):
    per word its register offset, shadow index, the operand-table entry it reads
    (``None`` for a record field; ``("out",)``, ``("opnd", k)`` or ``("eng", e, j)``),
    the word of that entry (0 base low, 1 base high, 2 bytes) and its kind
    (:data:`WALK_KINDS`). The offsets are those of :func:`call_regs`, in its order."""
    from .. import engines as eng

    out: list[dict[str, Any]] = []
    scalars = (csr.UNIT_SEL, csr.FRAMES, csr.FRAME_BYTES, csr.USER, csr.OUT_BASE,
               csr.OUT_BASE + 4, csr.OUT_BYTES)
    for i, off in enumerate(scalars):
        out.append({"off": off, "entry": ("out",) if i >= 4 else None,
                    "word": i - 4 if i >= 4 else 0, "kind": WALK_KINDS[i]})
    for k in range(n_opnd):
        for w, off in enumerate((csr.opnd_base(k), csr.opnd_base(k) + 4, csr.opnd_bytes(k))):
            kind = ("stream_lo", "stream_hi", "table")[w] if k == 0 else "table"
            out.append({"off": off, "entry": ("opnd", k), "word": w, "kind": kind})
    for e in range(n_eng):
        for j in range(3):
            base = eng.table_offset(e, j + 1)
            for w in range(3):
                out.append({"off": base + 4 * w, "entry": ("eng", e, j), "word": w,
                            "kind": "table"})
    for i, row in enumerate(out):
        row["sh_idx"] = i
    return out


def bus_transactions(requests: Iterable[tuple[str, bool, int, int]]
                     ) -> list[tuple[str, bool, int, int | None]]:
    """op_seq_bus's AXI-Lite transactions for the requests it took, in the order taken
    (``(client, write, offset, value)``; the writer is served first when both ask): one
    transaction each, a write with its value, a read with none; each response returns
    to its client."""
    return [(c, bool(w), int(a), int(d) if w else None) for c, w, a, d in requests]


def bus_grant(ex_valid: bool, wt_valid: bool) -> str | None:
    """Which client op_seq_bus takes when idle: the writer first."""
    return "ex" if ex_valid else "wt" if wt_valid else None


def arb(st_fe_go: bool, la_fe_go: bool, st_cmp_go: bool, la_cmp_go: bool, la_fe_sel: bool,
        la_fe_idx: int, pc: int, cmp_busy: bool, cmp_tab_addr: int, fe_addr: int,
        rec_aw: int = 9) -> dict[str, int]:
    """op_seq_arb: the fetch and compare requests of the step and the lookahead merged,
    the fetch's record index (the lookahead's while it fetches, else the PC) and the
    program store's reader (the compare while it runs, else the fetch)."""
    return {"fe_go": int(st_fe_go or la_fe_go), "cmp_go": int(st_cmp_go or la_cmp_go),
            "fe_idx": la_fe_idx if la_fe_sel else pc & ((1 << rec_aw) - 1),
            "rd_addr": cmp_tab_addr if cmp_busy else fe_addr}


def route(addr: int, p: dict[str, int] | None = None) -> int:
    """The slave op_seq_xbar sends an address to: 1 (the sequencer's registers) inside
    the window, else 0 (the shell, which answers every other offset)."""
    q = params(p)
    return 1 if q["SEQ_BASE"] <= addr < q["SEQ_END"] else 0


# ── the configuration hash: the golden of op_cfg_hash ─────────────────────────────────────
CRC_POLY = 0xEDB88320  # CRC-32 (IEEE 802.3, reflected), as zlib.crc32


def crc32_word(state: int, word: int) -> int:
    """One 32-bit word into a CRC-32 register (no init, no final inversion): the
    bit-serial loop op_cfg_hash unrolls, bits 0..31 of the word (its little-endian bytes,
    least significant bit first, as zlib)."""
    for i in range(32):
        bit = (state ^ (word >> i)) & 1
        state = (state >> 1) ^ (CRC_POLY if bit else 0)
    return state


def crc32_words(words: Iterable[int]) -> int:
    """zlib.crc32 of the words' little-endian bytes."""
    return zlib.crc32(b"".join((w & MASK32).to_bytes(4, "little") for w in words))


def cfg_words(regs: dict[int, int], n_eng: int, p: dict[str, Any]) -> list[int]:
    """The configuration op_cfg_hash sees, as 32-bit words in its order: unit select
    (``SEL_W`` bits), frames, frame bytes, cfg_user, output base (low, high), output
    bytes, operand k (base low, base high, bytes) for k < N_OPND, then each engine's
    entries 1..3 (base low, base high, bytes). ``regs``: the shell's register words."""
    from .. import engines as eng

    g = lambda off: regs.get(off, 0) & MASK32  # noqa: E731
    words = [g(csr.UNIT_SEL) & ((1 << p["SEL_W"]) - 1), g(csr.FRAMES), g(csr.FRAME_BYTES),
             g(csr.USER), g(csr.OUT_BASE), g(csr.OUT_BASE + 4), g(csr.OUT_BYTES)]
    for k in range(p["N_OPND"]):
        words += [g(csr.opnd_base(k)), g(csr.opnd_base(k) + 4), g(csr.opnd_bytes(k))]
    for k in range(n_eng):
        for j in range(1, 4):
            off = eng.table_offset(k, j)
            words += [g(off), g(off + 4), g(off + 8)]
    return words


def cfg_offsets(n_eng: int, p: dict[str, Any]) -> list[int]:
    """The register offsets of :func:`cfg_words`, in its order: what a host reads back
    to seed the golden walk with the shell's configuration before a program (the
    configuration hash covers every engine's tables, which a CALL without an engine
    block does not write)."""
    from .. import engines as eng

    offs = [csr.UNIT_SEL, csr.FRAMES, csr.FRAME_BYTES, csr.USER, csr.OUT_BASE,
            csr.OUT_BASE + 4, csr.OUT_BYTES]
    for k in range(p["N_OPND"]):
        offs += [csr.opnd_base(k), csr.opnd_base(k) + 4, csr.opnd_bytes(k)]
    for k in range(n_eng):
        for j in range(1, 4):
            off = eng.table_offset(k, j)
            offs += [off, off + 4, off + 8]
    return offs


def n_cfg_words(n_eng: int, p: dict[str, Any]) -> int:
    return 7 + 3 * p["N_OPND"] + 9 * n_eng


def cfg_hash(regs: dict[int, int], n_eng: int, p: dict[str, Any]) -> int:
    """The hash op_cfg_hash computes at a START: CRC-32 of :func:`cfg_words`."""
    return crc32_words(cfg_words(regs, n_eng, p))


def hash_chain(hashes: Iterable[int], start: int = 0) -> int:
    """HASH_ACC after these STARTs: CRC-32 over the concatenated hashes, continued from
    ``start`` (HASH_ACC before them; 0 after reset). op_cfg_hash chains every START since
    reset, so a host that reads HASH_ACC before a program can check every call's
    configuration hash of a program of any length from one read after it, whatever the
    trace (2^SEQ_TRACE_AW entries, wrapping) kept (package SQ4)."""
    return zlib.crc32(b"".join((h & MASK32).to_bytes(4, "little") for h in hashes),
                      start & MASK32)


# ── token values: the golden of op_seq_tokens ─────────────────────────────────────────────
def token_values(init: Sequence[int], stride: Sequence[int], t: int) -> list[int]:
    """``V[i] = init[i] + t * stride[i]`` modulo 2**64."""
    return [(a + t * s) & MASK64 for a, s in zip(init, stride, strict=True)]


# ── the host gate: the golden of op_seq_hostgate ──────────────────────────────────────────
def gate(addr: int, busy: bool, p: dict[str, int] | None = None) -> str:
    """What op_seq_hostgate does with a host write to byte offset ``addr``: ``"pass"``
    or ``"drop"`` (answered OKAY, not forwarded, the drop flag set). While the sequencer
    runs, writes to the shell are dropped, SOFT_RESET and the sequencer's window aside."""
    q = params(p)
    if not busy or q["SEQ_BASE"] <= addr < q["SEQ_END"] or addr == csr.SOFT_RESET:
        return "pass"
    return "drop"


# ── the wait: the golden of op_seq_wait ───────────────────────────────────────────────────
def wait_check(statuses: Sequence[int], result: int, expected: int, calls_seen: int,
               watchdog: int = 0) -> tuple[int, int]:
    """``(error code, STATUS polls)`` of one call: STATUS is polled (``statuses`` in
    order) until the call count is ``calls_seen + 1`` and busy is low; a count other
    than ``calls_seen`` or ``calls_seen + 1`` is ERR_CALLS; the count unchanged with busy
    low is ERR_START (the shell never took the START: it was still busy); then FEED_IDLE
    and RESULT are checked, in that order. ``watchdog`` (log2 cycles) is checked by the
    caller (cycles are not modelled here): a sequence that never completes returns
    ERR_WATCHDOG (the waiter has the call ended by SOFT_RESET first, as on ABORT)."""
    want = (calls_seen + 1) & 0xFFFF
    for k, st in enumerate(statuses):
        calls = st >> csr.CALLS_SHIFT
        if calls == want and not st & csr.BUSY:
            if not st & csr.FEED_IDLE:
                return ERR_FEED, k + 1
            return (ERR_NONE if result == expected else ERR_RESULT), k + 1
        if calls not in (calls_seen & 0xFFFF, want):
            return ERR_CALLS, k + 1
        if calls == calls_seen & 0xFFFF and not st & csr.BUSY:
            return ERR_START, k + 1
    return ERR_WATCHDOG, len(statuses)


def init_check(status: int) -> int:
    """The waiter's init: the shell's STATUS at a program's start; a shell still busy
    (a call of an earlier run, a host call) is ERR_BUSY, nothing is written."""
    return ERR_BUSY if status & csr.BUSY else ERR_NONE


# ── the trace: the golden of op_seq_trace ─────────────────────────────────────────────────
def trace_entry(call: int, unit: int, err: int, t_start: int, t_done: int,
                h: int) -> list[int]:
    """One trace entry: call index [15:0], unit [19:16], error code [27:24]; the cycle the
    START write was answered (cycles since the program's START, low 32 bits); the cycle
    the call was seen finished; the call's configuration hash."""
    return [(call & 0xFFFF) | ((unit & 0xF) << 16) | ((err & 0xF) << 24),
            t_start & MASK32, t_done & MASK32, h & MASK32]


def parse_trace(words: Sequence[int]) -> list[dict[str, int]]:
    out = []
    for k in range(0, len(words) - len(words) % TRACE_WORDS, TRACE_WORDS):
        w = words[k:k + TRACE_WORDS]
        out.append({"call": w[0] & 0xFFFF, "unit": (w[0] >> 16) & 0xF,
                    "err": (w[0] >> 24) & 0xF, "t_start": w[1], "t_done": w[2],
                    "hash": w[3]})
    return out


# ── the registers: the golden of op_seq_regs ──────────────────────────────────────────────
class RegisterFile:
    """What a write to the window stores and what a read returns. Live inputs (status,
    counters, hashes) are passed to :meth:`read`; the program store and the trace are
    lists the caller gives."""

    RW = (N_TOKENS, ENTRY, *(V_INIT + 4 * i for i in range(2 * N_V)),
          *(V_STRIDE + 4 * i for i in range(2 * N_V)))

    def __init__(self, p: dict[str, int] | None = None, n_eng: int = 0) -> None:
        self.p = params(p)
        self.n_eng = n_eng
        self.regs = dict.fromkeys(self.RW, 0)
        self.prog_addr = self.trace_addr = 0
        self.store: dict[int, int] = {}
        self.starts = self.aborts = 0
        self.store_words = table_word0(self.p) + (ENTRY_WORDS << self.p["SEQ_TAB_AW"])
        self.trace_words = TRACE_WORDS << self.p["SEQ_TRACE_AW"]

    def write(self, off: int, value: int, busy: bool = False) -> None:
        value &= MASK32
        if off == CTRL:
            self.starts += bool(value & START) and not busy
            self.aborts += bool(value & ABORT) and busy
        elif busy:
            return  # the program and its parameters are fixed while it runs
        elif off in self.regs:
            self.regs[off] = value
        elif off == PROG_ADDR:
            self.prog_addr = value % self.store_words
        elif off == PROG_DATA:
            self.store[self.prog_addr] = value
            self.prog_addr = (self.prog_addr + 1) % self.store_words
        elif off == TRACE_ADDR:
            self.trace_addr = value % self.trace_words

    def read(self, off: int, live: dict[str, int] | None = None,
             trace: Sequence[int] = ()) -> int:
        g = (live or {}).get
        if off == STATUS:
            return g("status", 0) & MASK32
        if off == MAGIC:
            return MAGIC_VALUE
        if off == CAPS:
            return caps(self.p, self.n_eng)
        if off in self.regs:
            return self.regs[off]
        simple = {TOKEN: "token", CALLS: "calls", ERR_INFO: "err_info",
                  TRACE_COUNT: "trace_count", CFG_HASH: "hash", HASH_ACC: "hash_acc",
                  HASH_COUNT: "hash_count"}
        if off in simple:
            return g(simple[off], 0) & MASK32
        if off in (CYCLES, CYCLES + 4):
            return (g("cycles", 0) >> (32 if off & 4 else 0)) & MASK32
        if off == PROG_ADDR:
            return self.prog_addr
        if off == TRACE_ADDR:
            return self.trace_addr
        if off == TRACE_DATA:
            w = trace[self.trace_addr] if self.trace_addr < len(trace) else 0
            self.trace_addr = (self.trace_addr + 1) % self.trace_words
            return w
        return 0

    def v(self) -> tuple[list[int], list[int]]:
        """``(V_INIT, V_STRIDE)`` as 64-bit values."""
        def pair(base: int, i: int) -> int:
            return self.regs[base + 8 * i] | (self.regs[base + 8 * i + 4] << 32)
        return ([pair(V_INIT, i) for i in range(N_V)],
                [pair(V_STRIDE, i) for i in range(N_V)])


# ── the whole program: the golden of op_seq_step (and the sequencer as a whole) ────────────
@dataclass
class CallTrace:
    """One executed CALL: its record index, token, the writes it issued (START last),
    the shell's configuration at START and its hash, the expected RESULT bytes."""

    pc: int
    t: int
    rec: Record
    writes: list[tuple[int, int]]
    regs: dict[int, int]
    hash: int
    expected: int


@dataclass
class RunResult:
    calls: list[CallTrace]
    halted: str  # "done" or the error's name
    err: int
    pc: int
    t: int
    writes: list[tuple[int, int]]  # every register write the program issued, in order

    @property
    def hashes(self) -> list[int]:
        return [c.hash for c in self.calls]


def run(records: Sequence[Record], table: Sequence[tuple[int, int]], *, n_tokens: int = 1,
        entry_pc: int = 0, v_init: Sequence[int] = (0,) * N_V,
        v_stride: Sequence[int] = (0,) * N_V, n_eng: int = 0, n_units: int = 16,
        p_slot: dict[str, Any] | None = None, p: dict[str, int] | None = None,
        execute: Callable[[CallTrace], int] | None = None,
        initial_regs: dict[int, int] | None = None,
        max_records: int = 1 << 24) -> RunResult:
    """Walk the program as op_seq_step does. Each CALL is expanded (:func:`expand`, the
    shadow starting empty) and handed to ``execute`` (it runs the call on a backend and
    returns the RESULT bytes; None: the expected bytes); a RESULT that differs halts with
    ERR_RESULT. Returns every call with the shell's register words at its START (those
    the program wrote over ``initial_regs``, the shell's words before the program;
    default: all zero, the shell after reset) and their configuration hash."""
    from . import config

    q = params(p)
    ps = p_slot or config.params()
    n_opnd = int(ps.get("N_OPND", 4))
    n_rec = 1 << q["SEQ_REC_AW"]
    pc, t, steps = 0, 0, 0
    v = list(v_init)
    shadow: dict[int, int] = {}
    state = dict(initial_regs or {})  # the shell's register words as written
    calls: list[CallTrace] = []
    writes: list[tuple[int, int]] = []

    def halt(err: int) -> RunResult:
        return RunResult(calls, "done" if err == ERR_NONE else ERRORS[err], err, pc, t,
                         writes)

    while True:
        steps += 1
        if steps > max_records:
            raise RuntimeError(f"program did not halt within {max_records} records")
        if pc >= n_rec:
            return halt(ERR_PC)
        rec = records[pc] if pc < len(records) else Record(op=0)  # past it: a zero word
        if rec.op == OP_CALL:
            if rec.unit >= n_units:
                return halt(ERR_UNIT)
            try:
                w = expand(rec, table, v, n_eng, shadow, n_opnd)
            except IndexError:
                return halt(ERR_INDEX)
            writes += w
            state.update(w[:-1])
            ct = CallTrace(pc, t, rec, w, dict(state), cfg_hash(state, n_eng, ps),
                           rec.expected)
            calls.append(ct)
            got = rec.expected if execute is None else execute(ct)
            if got != rec.expected:
                return halt(ERR_RESULT)
            pc += 1
        elif rec.op == OP_WRITE:
            if protected(rec.offset, q, int(ps.get("AXIL_ADDR_W", AXIL_ADDR_W))):
                return halt(ERR_PROT)  # nothing written, the PC at the record
            w = expand(rec, table, v, n_eng, shadow, n_opnd)
            writes += w
            state.update(w)
            pc += 1
        elif rec.op == OP_LOOP:
            t += 1
            v = [(a + s) & MASK64 for a, s in zip(v, v_stride, strict=True)]
            pc = entry_pc if t < n_tokens else pc + 1
        elif rec.op == OP_HALT:
            return halt(ERR_NONE)
        else:
            return halt(ERR_OP)


def disassemble(records: Sequence[Record], table: Sequence[tuple[int, int]],
                units: Sequence[str] = ()) -> str:
    """A listing of the program, one line per record (``asp seq dis``)."""
    def ent(i: int) -> str:
        if i == NONE:
            return "-"
        if 0 <= i < len(table):
            b, n = table[i]
            return f"#{i}({b:#x},{n})"
        return f"#{i}(?)"

    lines = []
    for k, r in enumerate(records):
        name = OPS.get(r.op, f"op{r.op}")
        if r.op == OP_CALL:
            u = units[r.unit] if r.unit < len(units) else f"unit{r.unit}"
            b = " ".join(f"{k2}+V{i}" for k2, i in r.bind.items())
            lines.append(f"{k:4d} CALL  {u:<16} frames {r.frames} x {r.frame_bytes} B "
                         f"user {r.cfg_user:#x} out {ent(r.out)} in "
                         + " ".join(ent(i) for i in r.opnds)
                         + (f" eng #{r.eng}" if r.eng is not None else "")
                         + f" expect {r.expected} B" + (f" [{b}]" if b else "")
                         + (f" watchdog 2^{r.watchdog}" if r.watchdog else ""))
        elif r.op == OP_WRITE:
            lines.append(f"{k:4d} WRITE {r.offset:#05x} = {r.value:#x}"
                         + (f" + V{r.bind['value']}" if "value" in r.bind else ""))
        else:
            lines.append(f"{k:4d} {name}")
    return "\n".join(lines)


def loop_line(n_tokens: int = 1, entry_pc: int = 0, v_init: Sequence[int] = (0,) * N_V,
              v_stride: Sequence[int] = (0,) * N_V) -> str:
    """The program's loop parameters as one line (the start registers' values)."""
    return (f"loop n_tokens {int(n_tokens)} entry {int(entry_pc)} v_init "
            f"{[int(v) for v in v_init]} v_stride {[int(v) for v in v_stride]}")


def digest(listing: str, loop: str) -> str:
    """The program's identity (``tools.program_sha256`` of a program-run record): the
    sha256 of its listing (:func:`disassemble`: every record field, the table entries it
    names, the unit names) and its loop line (:func:`loop_line`), newline-joined. Two
    programs with the same digest make the same register writes on the same kernel."""
    import hashlib

    return hashlib.sha256((listing.rstrip("\n") + "\n" + loop + "\n").encode()).hexdigest()


# ── the host's side: loading and starting a program ──────────────────────────────────────
def program_writes(records: Sequence[Record], table: Sequence[tuple[int, int]],
                   p: dict[str, int] | None = None) -> list[tuple[int, int]]:
    """The register writes that load a program (records from word 0, the table from
    :func:`table_word0`), through PROG_ADDR / PROG_DATA."""
    q = params(p)
    if len(records) > 1 << q["SEQ_REC_AW"] or len(table) > 1 << q["SEQ_TAB_AW"]:
        raise ValueError(f"{len(records)} records, {len(table)} table entries: the store "
                         f"holds {1 << q['SEQ_REC_AW']} and {1 << q['SEQ_TAB_AW']}")
    out = [(PROG_ADDR, 0)]
    for r in records:
        out += [(PROG_DATA, w) for w in encode(r)]
    if table:
        out.append((PROG_ADDR, table_word0(q)))
        out += [(PROG_DATA, w) for w in table_words(table)]
    return out


def start_writes(n_tokens: int = 1, entry_pc: int = 0, v_init: Sequence[int] = (0,) * N_V,
                 v_stride: Sequence[int] = (0,) * N_V) -> list[tuple[int, int]]:
    """The register writes that set a program's parameters and START it."""
    out = [(N_TOKENS, n_tokens), (ENTRY, entry_pc)]
    for i in range(N_V):
        out += [(V_INIT + 8 * i, v_init[i] & MASK32), (V_INIT + 8 * i + 4, v_init[i] >> 32),
                (V_STRIDE + 8 * i, v_stride[i] & MASK32),
                (V_STRIDE + 8 * i + 4, v_stride[i] >> 32)]
    return out + [(CTRL, START)]


def status_fields(status: int) -> dict[str, int]:
    """STATUS decoded."""
    return {"busy": status & 1, "done": (status >> 1) & 1, "error": (status >> 2) & 1,
            "dropped": (status >> 3) & 1, "overrun": (status >> 4) & 1,
            "code": (status >> CODE_SHIFT) & 0xF, "pc": status >> PC_SHIFT}


def trace_listing(entries: Sequence[dict[str, int]], units: Sequence[str] = (),
                  clk_mhz: float | None = None) -> str:
    """A listing of a run's trace (``asp seq trace``): per call its index, unit, halt code,
    the cycle its START was answered and the cycle it was seen done (from the program's
    START), its length, the gap from the previous call's done to its START, and its
    configuration hash; then the median gap (in microseconds too at ``clk_mhz``)."""
    def us(c: float) -> str:
        return f" ({c / clk_mhz:.3f} us)" if clk_mhz else ""

    lines = [f"{'call':>5} {'unit':<16} {'err':<12} {'start':>10} {'done':>10} "
             f"{'cycles':>8} {'gap':>6}  hash"]
    gaps = []
    for k, e in enumerate(entries):
        u = units[e["unit"]] if e["unit"] < len(units) else f"unit{e['unit']}"
        gap = ""
        if k:
            g = (e["t_start"] - entries[k - 1]["t_done"]) & MASK32
            gaps.append(g)
            gap = str(g)
        lines.append(f"{e['call']:5d} {u:<16} {ERRORS.get(e['err'], e['err'])!s:<12} "
                     f"{e['t_start']:10d} {e['t_done']:10d} "
                     f"{(e['t_done'] - e['t_start']) & MASK32:8d} {gap:>6}  {e['hash']:#010x}")
    if gaps:
        g = sorted(gaps)
        lines.append(f"{len(entries)} calls; gap between calls: median {g[len(g) // 2]}"
                     f"{us(g[len(g) // 2])}, min {g[0]}, max {g[-1]} cycles")
    return "\n".join(lines)
