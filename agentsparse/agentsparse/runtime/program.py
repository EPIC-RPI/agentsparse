"""Programs for the on-card call sequencer (``harness/operator/model/seq.py``, a kernel
built with ``asp deploy build --sequencer``): record a run of calls, compile it into
sequencer records and an operand table, and run it as one program, or call by call as
the host does today, on ``golden``, ``fastsim`` or the card.

    with sess.program(sess2) as prog:        # calls of both sessions are recorded,
        y = sess.call(x, w)                   # not run: each returns its output tensor
        z = sess2.call(q, y, resident=img)    # (chaining through card memory works)
    prog.compile(units=["op_passthrough", "op_dense_small", "op_spa"])
    print(prog.listing())                     # asp seq dis: one line per record
    ref = prog.golden()                       # the whole program on the golden functions
    out = prog.run_fastsim(mode="seq")        # the kernel with the sequencer, one simulation
    host = prog.run_fastsim(mode="host")      # the same calls as the runtime makes them

While recording, a host array operand is placed in card memory for the program (its own
tensor, never a pooled staging buffer: every call of a program reads its own operands)
and every output is a card tensor; a call returns that tensor. The program's memory stays
allocated while the :class:`Program` lives.

**What is compared.** Every run returns the bytes of every call's output region and the
configuration hash of every START (``op_cfg_hash`` in the kernel; the golden model's
``seq.cfg_hash`` here); a sequencer-driven run must give the host-driven run's bytes and
hashes, and both the golden program's. **A long program** (more calls than the trace's
``2^SEQ_TRACE_AW`` entries, which wrap) is checked through ``op_cfg_hash``'s chain: the host
reads HASH_ACC and HASH_COUNT before START and compares them after with the chain of the
golden walk's hashes (``seq.hash_chain``), so every call's configuration counts, not only
the trace's last entries. **A program that stays loaded:** :meth:`Program.loop` runs one
token's calls for N tokens (LOOP, the stream and output bases moved by ``t * stride``), and
``run_card(load=False)`` STARTs the program already in the store again (new ``V_INIT``)
without writing its records. **The register shadow:** a program run writes the
shell's registers behind the runtime's back; on the card :meth:`Program.run_card` clears
the session's register shadow afterwards, so the next host call writes every word
(``runtime/card.py``, the shadow after a soft reset).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.harness.operator.model import csr
from agentsparse.harness.operator.model import seq as S

from . import layout as lay
from .session import Buffer, CallPlan, CardTensor, RuntimeCallError, Session


@dataclass
class RecordedCall:
    """One recorded call: the session that made it, its plan, its output tensor."""

    sess: Session
    plan: CallPlan
    out: CardTensor | None
    bind: dict[str, int] = field(default_factory=dict)  # seq.Record binds (loops)


class Recorder:
    """``sess.program(*others)``: while active, calls of these sessions are recorded."""

    def __init__(self, sessions: list[Session]) -> None:
        self.sessions = sessions
        self.capturing = False
        self.calls: list[RecordedCall] = []
        self.keep: list[Any] = []  # tensors the program owns (staged operands, outputs)
        self._last: tuple[CallPlan, Any] | None = None

    def __enter__(self) -> Program:
        for s in self.sessions:
            if getattr(s, "_recorder", None) is not None:
                raise RuntimeCallError("a session records one program at a time")
            s._recorder = self  # type: ignore[attr-defined]
        self.program = Program(self)
        return self.program

    def __exit__(self, *exc: Any) -> None:
        for s in self.sessions:
            s._recorder = None  # type: ignore[attr-defined]

    def record(self, sess: Session, operands: tuple[Any, ...], *, out: Any = None,
               cfg: dict[str, Any] | None = None, resident: Any = None,
               params: dict[str, Any] | None = None) -> Any:
        """Session.call while recording: host operands placed, output kept on the card,
        the plan captured instead of run."""
        given = list(operands) + ([resident] if resident is not None else [])
        specs = sess.unit.operands
        placed = []
        for k, v in enumerate(given):
            spec = specs[k] if k < len(specs) else None
            if spec is None or not isinstance(v, np.ndarray):  # card tensors, None, ...
                placed.append(v)
                continue
            if sess.engines is not None and spec["role"] == "resident":
                raise RuntimeCallError(f"operand {spec['name']}: record an engine array's "
                                       "resident operands as sess.replicate / per_engine")
            ch = sess._stage_channel(spec["opnd"], spec)
            t = sess.to(np.asarray(v), layout=spec["layout"], channel=ch)
            self.keep.append(t)
            placed.append(t)
        res = placed[:len(operands)]
        kw: dict[str, Any] = {"out": out if isinstance(out, CardTensor) else "card",
                              "cfg": cfg, "params": params}
        if resident is not None:
            kw["resident"] = placed[-1]
        self.capturing = True
        try:
            result = sess.call(*res, **kw)
        finally:
            self.capturing = False
        assert self._last is not None
        plan, otensor = self._last
        self._last = None
        if otensor is not None:
            self.keep.append(otensor)
        self.calls.append(RecordedCall(sess, plan, otensor))
        return result

    def capture(self, plan: CallPlan, otensor: Any) -> Any:
        """Session._finish while recording: keep the plan, run nothing."""
        self._last = (plan, otensor)
        return otensor


@dataclass
class Compiled:
    records: list[S.Record]
    table: list[tuple[int, int]]
    units: list[str]
    call_records: list[int]  # record index of each recorded call
    n_eng: int
    n_tokens: int = 1
    entry_pc: int = 0
    v_init: list[int] = field(default_factory=lambda: [0] * S.N_V)
    v_stride: list[int] = field(default_factory=lambda: [0] * S.N_V)


class Program:
    """A recorded run of calls (``Session.program``), its compiled form and its runs."""

    def __init__(self, rec: Recorder) -> None:
        self.rec = rec
        self.compiled: Compiled | None = None
        self.loop_n: int | None = None  # Program.loop: tokens and V strides
        self.loop_stride: list[int] | None = None
        self.loaded: tuple[int, str] | None = None  # (card, digest) of the last load

    @property
    def calls(self) -> list[RecordedCall]:
        return self.rec.calls

    # -- compile -------------------------------------------------------------------------
    def compile(self, units: list[str], *, watchdog_s: float | None = None,
                clk_mhz: float = 300.0, n_tokens: int | None = None,
                v_init: list[int] | None = None, v_stride: list[int] | None = None,
                binds: dict[int, dict[str, int]] | None = None,
                p: dict[str, int] | None = None) -> Compiled:
        """Records for the calls on a kernel with ``units`` (its unit-select order): each
        call a CALL (its operand entries, output entry and engine block in the operand
        table, its expected RESULT bytes), then HALT; with ``n_tokens`` > 1 a LOOP back to
        the first record (``binds``: per call index, ``{"stream" | "out" | "user": i}``,
        that value + V[i]). ``watchdog_s``: each call's watchdog (rounded up to a power of
        two cycles at ``clk_mhz``); None: none. ``n_tokens`` and ``v_stride`` default to
        :meth:`loop`'s (else 1 token, no strides)."""
        if n_tokens is None:
            n_tokens = self.loop_n or 1
        if v_stride is None and self.loop_stride is not None:
            v_stride = list(self.loop_stride)
        table: list[tuple[int, int]] = []
        index: dict[tuple[int, int], int] = {}

        def entry(base: int, n: int) -> int:
            if (base, n) == (0, 0):
                return S.NONE
            if (base, n) not in index:
                index[(base, n)] = len(table)
                table.append((base, n))
            return index[(base, n)]

        wd = 0
        if watchdog_s:
            wd = max(1, math.ceil(math.log2(watchdog_s * clk_mhz * 1e6)))
            if wd > S.WATCHDOG_MAX:  # op_seq_wait's counter: 2^39 cycles at most
                raise RuntimeCallError(f"watchdog {watchdog_s} s is 2^{wd} cycles at "
                                       f"{clk_mhz} MHz; the sequencer counts up to "
                                       f"2^{S.WATCHDOG_MAX}")
        records: list[S.Record] = []
        call_records = []
        n_eng = 0
        for k, c in enumerate(self.calls):
            plan = c.plan
            if plan.unit.name not in units:
                raise RuntimeCallError(f"{plan.unit.name} is not among the kernel's units "
                                       f"{units}")
            ops = [entry(b.address if b is not None else 0, n if b is not None else 0)
                   for b, n in plan.entries]
            ops += [S.NONE] * (4 - len(ops))
            eng = None
            if plan.engine_tables is not None:
                n_eng = len(plan.engine_tables)
                eng = len(table)
                for t in plan.engine_tables:  # N x 3 consecutive entries, never shared
                    for b, n in t:
                        table.append((b.address if b is not None else 0, n))
            records.append(S.Record(
                S.OP_CALL, unit=units.index(plan.unit.name), frames=plan.frames,
                frame_bytes=plan.frame_bytes, cfg_user=plan.cfg_user,
                out=entry(plan.out.address, plan.out_capacity), opnds=tuple(ops[:4]),
                eng=eng, expected=plan.frames * plan.out_frame_bytes, watchdog=wd,
                bind=dict((binds or {}).get(k, c.bind))))
            call_records.append(len(records) - 1)
        if n_tokens > 1:
            records.append(S.Record(S.OP_LOOP))
        records.append(S.Record(S.OP_HALT))
        q = S.params(p)
        if len(records) > 1 << q["SEQ_REC_AW"] or len(table) > 1 << q["SEQ_TAB_AW"]:
            raise RuntimeCallError(f"{len(records)} records and {len(table)} table entries; "
                                   f"the program store holds {1 << q['SEQ_REC_AW']} and "
                                   f"{1 << q['SEQ_TAB_AW']} (--sequencer parameters)")
        self.compiled = Compiled(records, table, list(units), call_records, n_eng, n_tokens,
                                 0, list(v_init or [0] * S.N_V),
                                 list(v_stride or [0] * S.N_V))
        self.check_out_pages()
        return self.compiled

    def check_out_pages(self) -> None:
        """Every token's output of a call whose output base moves with a token value must
        be written in bursts that stay inside a 4 KiB page: the drain (``mp_drain``)
        writes MAX_BURST-beat bursts from the output base and takes that base as page
        aligned, so a base moved by a stride that is not a multiple of the burst can make
        a burst cross a page (fastsim's AXI monitor: "bad write burst", package SQ4).
        Raises RuntimeCallError naming the call and token."""
        from agentsparse.harness.memory_path.model.drain import write_bursts

        c = self._need()
        for k, rc in enumerate(self.calls):
            i = rc.bind.get("out")
            if i is None:
                continue
            p = rc.plan.p
            page, bb = int(p["PAGE_BYTES"]), int(p["BEAT_BYTES"])
            beats = -(-rc.plan.frames * rc.plan.out_frame_bytes // bb)
            for t in range(c.n_tokens):
                base = (rc.plan.out.address + c.v_init[i] + t * c.v_stride[i]) & S.MASK64
                for a, n in write_bursts(beats, p, base):
                    if a // page != (a + n * bb - 1) // page:
                        raise RuntimeCallError(
                            f"call {k}, token {t}: the output burst at {a:#x} ({n} beats) "
                            f"crosses a {page}-byte page (the drain takes the output base as "
                            f"page aligned): give each token's output slot a multiple of "
                            f"{int(p['MAX_BURST']) * bb} bytes (or of {page}), e.g. a wider "
                            f"output tensor in Program.loop")

    def loop(self, n_tokens: int, *, stream: dict[int, CardTensor] | None = None,
             out: dict[int, CardTensor] | None = None,
             user: dict[int, int] | None = None) -> list[int]:
        """Make the recorded calls one token of a program that runs ``n_tokens`` tokens
        (a LOOP back to the first record, :meth:`compile`). Recorded call ``k`` then reads
        its stream (operand 0) from ``stream[k]`` and writes its output into ``out[k]``:
        card tensors holding every token's data one after the other, token t at
        ``t * nbytes / n_tokens`` (the sequencer adds ``V[i] = t * stride`` to the
        recorded base, ``base + t * stride``: the sequencer's per-token address offset);
        ``user[k]`` is added to call k's cfg_user per token (a position-dependent word).
        Calls whose stride is equal share one token value; at most four strides. Each call keeps its
        recorded per-token geometry (frames, stream bytes, output capacity), and a token's
        slice must hold it. Returns the strides (``V_STRIDE``)."""
        if n_tokens < 1:
            raise RuntimeCallError(f"n_tokens {n_tokens}: at least one token")
        strides: list[int] = []

        def v_of(stride: int) -> int:
            if stride not in strides:
                if len(strides) == S.N_V:
                    raise RuntimeCallError(f"more than {S.N_V} distinct strides "
                                           f"({strides} and {stride}): the sequencer has "
                                           f"{S.N_V} token values")
                strides.append(stride)
            return strides.index(stride)

        def per_token(t: CardTensor, need: int, what: str, k: int) -> int:
            if t.nbytes % n_tokens:
                raise RuntimeCallError(f"call {k}: {what} tensor of {t.nbytes} bytes does "
                                       f"not split into {n_tokens} tokens")
            step = t.nbytes // n_tokens
            if step < need:
                raise RuntimeCallError(f"call {k}: {what} holds {step} bytes per token, the "
                                       f"call needs {need}")
            return step

        n_calls = len(self.calls)
        for name, given in (("stream", stream), ("out", out), ("user", user)):
            bad = sorted(set(given or {}) - set(range(n_calls)))
            if bad:
                raise RuntimeCallError(f"loop {name}: calls {bad}; {n_calls} were recorded")
        binds: dict[int, dict[str, int]] = {}
        for k, rc in enumerate(self.calls):
            plan, b = rc.plan, dict(rc.bind)
            if stream and k in stream:
                t = stream[k]
                need = plan.entries[0][1]
                step = per_token(t, need, "stream", k)
                plan.entries[0] = (t._buf, need)
                b["stream"] = v_of(step)
                self.rec.keep.append(t)
            if out and k in out:
                t = out[k]
                step = per_token(t, plan.out_capacity, "out", k)
                plan.out = t._buf
                b["out"] = v_of(step)
                self.rec.keep.append(t)
            if user and k in user:
                b["user"] = v_of(int(user[k]) & S.MASK32)
            binds[k] = b
        for k, b in binds.items():
            self.calls[k].bind = b
        self.loop_n = int(n_tokens)
        self.loop_stride = strides + [0] * (S.N_V - len(strides))
        self.compiled = None
        return list(self.loop_stride)

    def _need(self) -> Compiled:
        if self.compiled is None:
            raise RuntimeCallError("compile the program first (Program.compile)")
        return self.compiled

    def listing(self) -> str:
        c = self._need()
        return S.disassemble(c.records, c.table, c.units)

    def digest(self) -> str:
        """The program's identity (``seq.digest`` of its listing and loop line):
        ``tools.program_sha256`` of its program-run records (``bridge.program_run``)."""
        c = self._need()
        return S.digest(self.listing(), S.loop_line(c.n_tokens, c.entry_pc, c.v_init,
                                                    c.v_stride))

    def writes(self) -> list[tuple[int, int]]:
        """The host's register writes that load and START the program."""
        c = self._need()
        return S.program_writes(c.records, c.table) + S.start_writes(
            c.n_tokens, c.entry_pc, c.v_init, c.v_stride)

    def walk(self, initial_regs: dict[int, int] | None = None) -> S.RunResult:
        """The program as the sequencer walks it (no unit run: every RESULT as expected).
        ``initial_regs``: the shell's configuration words before the program (default:
        all zero, a shell after reset); the configuration hash covers words a call may
        not write (every engine's tables), so on a card that ran other calls first the
        hashes match only from a read-back (:meth:`run_card` does it)."""
        c = self._need()
        return S.run(c.records, c.table, n_tokens=c.n_tokens, entry_pc=c.entry_pc,
                     v_init=c.v_init, v_stride=c.v_stride, n_eng=c.n_eng,
                     n_units=len(c.units), p_slot=self.calls[0].plan.p if self.calls else None,
                     initial_regs=initial_regs)

    # -- memory --------------------------------------------------------------------------
    def buffers(self) -> list[Buffer]:
        """Every buffer the program's calls touch (operands, engine images, outputs)."""
        seen: dict[int, Buffer] = {}
        for c in self.calls:
            p = c.plan
            bufs = [b for b, _ in p.entries if b is not None] + [p.out]
            for t in p.engine_tables or []:
                bufs += [b for b, _ in t if b is not None]
            for b in bufs:
                seen.setdefault(b.address, b)
        return sorted(seen.values(), key=lambda b: b.address)

    def out_regions(self) -> list[tuple[int, int]]:
        """``(address, bytes)`` of every call's output (its expected bytes)."""
        return [(c.plan.out.address, c.plan.frames * c.plan.out_frame_bytes)
                for c in self.calls]

    def image(self) -> list[tuple[int, bytes]]:
        """The memory image a run starts from: each buffer's bytes as they are now."""
        out = []
        for b in self.buffers():
            b.sync_from_device(b.nbytes)
            out.append((b.address, b.host[:b.nbytes].tobytes()))
        return out

    # -- the golden program --------------------------------------------------------------
    def golden(self) -> dict[str, Any]:
        """The program on the golden functions, through the sequencer's golden walk: each
        CALL's operands read at the addresses its register words name (token values
        added), its golden output written at its output base, in program order (a call
        reads what an earlier one wrote). Returns ``regions`` (every executed call's
        output region as it stood when that call was over: a later call that writes the
        same output does not hide an earlier one's bytes), ``final_regions`` (the same
        regions after the program), every START's configuration and hash."""
        c = self._need()
        mem = _Memory(self.image())
        plans = {c.call_records[k]: rc.plan for k, rc in enumerate(self.calls)}
        p_slot = self.calls[0].plan.p if self.calls else None
        at_call: list[bytes] = []

        def execute(ct: S.CallTrace) -> int:
            plan = plans[ct.pc]
            y = _golden_at(plan, ct.regs, mem)
            ob = lay.to_bytes(y, plan.unit.out["layout"], plan.p["BEAT_BYTES"])
            base = ct.regs[csr.OUT_BASE] | ct.regs[csr.OUT_BASE + 4] << 32
            mem.write(base, ob)
            at_call.append(mem.read(base, ct.expected))
            return len(ob)

        r = S.run(c.records, c.table, n_tokens=c.n_tokens, entry_pc=c.entry_pc,
                  v_init=c.v_init, v_stride=c.v_stride, n_eng=c.n_eng, n_units=len(c.units),
                  p_slot=p_slot, execute=execute)
        if r.err != S.ERR_NONE:
            raise RuntimeCallError(f"golden program halted: {r.halted} at record {r.pc}")
        return {"regions": at_call,
                "final_regions": [mem.read(a, n) for a, n in self.out_regions_all(r)],
                "hashes": r.hashes, "run": r, "hash_acc": S.hash_chain(r.hashes)}

    def out_regions_all(self, r: S.RunResult) -> list[tuple[int, int]]:
        """Every executed call's output region (token values applied)."""
        out = []
        for ct in r.calls:
            base = ct.regs[csr.OUT_BASE] | ct.regs[csr.OUT_BASE + 4] << 32
            out.append((base, ct.expected))
        return out

    # -- fastsim -------------------------------------------------------------------------
    def run_fastsim(self, mode: str = "seq", *, build_dir: str | Path | None = None,
                    checked: bool = True, max_cycles: int | None = None,
                    timeout: int = 3600, engines: dict[str, Any] | None = None,
                    memory: dict[str, str] | None = None,
                    keep: bool = False, soft_reset: bool = False,
                    extra_regions: list[tuple[int, int]] | None = None) -> dict[str, Any]:
        """The program on the kernel with the sequencer under the compiled simulation:
        ``mode="seq"`` loads it through the register window and STARTs it, ``"host"``
        makes the same calls as the card runtime does. Returns
        ``fastsim.program.simulate``'s result with ``regions`` (every executed call's
        output bytes when it was over, in call order; compare with :meth:`golden`'s, call
        by call), ``final_regions`` (after the program) and ``hashes`` (op_cfg_hash at
        each START). ``extra_regions`` (``(address, bytes)``: a resident image a writer
        fills) are read after the program, at ``final_regions[n_calls + i]``. Units of
        several studies get one include directory (``harness/operator/headers.py``)."""
        from agentsparse.harness.operator.fastsim import program as fprog
        from agentsparse.verify import prove

        c = self._need()
        walk = self.walk()
        units = c.units
        sources: list[Any] = []
        incs: list[Any] = []
        import tempfile

        bdir = Path(build_dir) if build_dir else Path(tempfile.mkdtemp(prefix="asp_prog_"))
        build_dir = bdir
        groups: dict[str, tuple[str, list[Any], list[Any]]] = {}
        for rc in self.calls:
            u = rc.plan.unit
            if u.name in units and u.sources:
                own = u.sources_for(rc.plan.unit_params)  # an hls point: its own RTL
                for s in own:
                    if s not in sources:
                        sources.append(s)
                ud = (u.headers(bdir / "unit_gen" / u.name, rc.plan.unit_params)
                      if u.headers else u.include_dirs)
                incs += [i for i in ud if i not in incs]
                sources += [q for q in prove.sim_sources(list(u.sources), root=u.root)
                            if q not in sources]
                groups.setdefault(u.name, (f"{u.name} ({u.root})", list(ud), list(own)))
        if len({str(rc.plan.unit.root) for rc in self.calls
                if rc.plan.unit.root is not None}) > 1:  # two studies: one include path
            from agentsparse.harness.operator import headers
            from agentsparse.harness.operator.model import config as slot_config

            shell = bdir / "kernel_inc" / "shell"
            slot_config.emit(shell, None)
            incs = headers.merge(bdir / "kernel_inc" / "units",
                                 [(lb, [Path(i) for i in d], [Path(x) for x in s])
                                  for lb, d, s in groups.values()], shell=shell)
        regions = self.out_regions_all(walk) + list(extra_regions or [])
        kw: dict[str, Any] = {"units": units, "mem": self.image(), "mode": mode,
                              "regions": regions, "extra_sources": sources,
                              "include_dirs": incs, "build_dir": build_dir,
                              "checked": checked, "max_cycles": max_cycles,
                              "timeout": timeout, "keep": keep}
        if engines:
            kw["engines"] = engines
        if memory:  # shell masters bound elsewhere (asp deploy build --bind), as sessions take
            kw["memory"] = dict(memory)
        if soft_reset:  # the kernel with op_soft_reset, as --sequencer bitstreams have it
            kw["soft_reset"] = True
        if mode == "seq":
            kw["pwrites"] = self.writes()
        else:
            kw["hcalls"] = [{"regs": S.call_regs(ct.rec, c.table, S.token_values(
                c.v_init, c.v_stride, ct.t), c.n_eng), "expected": ct.expected}
                for ct in walk.calls]
        out = fprog.simulate(**kw)
        if out.get("ok"):
            out["hash_list"] = [h for _, h in out["hashes"]]
        return out

    # -- the card -----------------------------------------------------------------------
    def run_card(self, sess: Session, timeout_s: float = 60.0, *, load: bool = True,
                 v_init: list[int] | None = None) -> dict[str, Any]:
        """The program on the card (a bitstream with ``"sequencer"`` and ``"soft_reset"``
        in its build.json): the shell's configuration read back (the golden walk starts
        from it, so per-call hashes compare even after other calls ran), the program
        loaded and STARTed through the register window, the sequencer's STATUS polled,
        its trace (the last ``2^SEQ_TRACE_AW`` calls, oldest first) and the hashes read.
        Whatever happens, the session's register shadow is cleared and its call count
        re-read afterwards (the shell's words changed behind it), and a halt that left
        the shell busy is ended by a soft reset. The program's buffers are read from the
        card before and after (the card holds them: host operands were placed when
        recorded, chained outputs are on the card); nothing is pushed from host
        mirrors, which may be stale.

        Every call's configuration hash is checked through op_cfg_hash's chain (HASH_ACC
        and HASH_COUNT read before START and after the halt: ``chain``), the trace's
        entries one by one (``hashes_equal``). ``load=False``: the program this
        :class:`Program` last loaded on this card is STARTed again without writing its
        records (``v_init``: new token values, e.g. the next batch of tokens); the timing
        splits ``load_s`` (the records' writes) from ``run_s`` (START to the halt seen)."""
        import json
        import time

        card = getattr(sess.backend, "card", None)
        if card is None or sess.backend.name != "card":
            raise RuntimeCallError("run_card needs a card session")
        c = self._need()
        build = json.loads(Path(card.xclbin).with_name("build.json").read_text())
        seq = build.get("sequencer")
        if not seq:
            raise RuntimeCallError(f"{card.xclbin} has no sequencer (asp deploy build "
                                   "--sequencer)")
        if not build.get("soft_reset"):
            raise RuntimeCallError(f"{card.xclbin} has the sequencer without soft reset: "
                                   "ABORT could not end a running call (rebuild with "
                                   "--soft-reset)")
        if card.read(S.MAGIC) != S.MAGIC_VALUE:
            raise RuntimeCallError("the sequencer's MAGIC does not answer")
        p_slot = self.calls[0].plan.p if self.calls else None
        from agentsparse.harness.operator.model import config

        ps = p_slot or config.params()
        if v_init is not None:
            c.v_init = [int(x) & S.MASK64 for x in v_init] + [0] * (S.N_V - len(v_init))
            self.check_out_pages()
        ident = (id(card), S.digest(self.listing(), ""))  # the records and table only
        if not load and self.loaded != ident:
            raise RuntimeCallError("run_card(load=False): this program is not the one last "
                                   "loaded on this card (load it once with load=True)")
        before = {off: card.read(off) for off in S.cfg_offsets(c.n_eng, ps)}
        walk = self.walk(initial_regs=before)
        for b in self.buffers():
            b.sync_from_device(b.nbytes)
        acc0, cnt0 = card.read(S.HASH_ACC), card.read(S.HASH_COUNT)
        st = 0
        try:
            t0 = time.perf_counter()
            if load:
                self.loaded = None
                for off, val in S.program_writes(c.records, c.table):
                    card.write(off, val)
                self.loaded = ident
            t1 = time.perf_counter()
            for off, val in S.start_writes(c.n_tokens, c.entry_pc, c.v_init, c.v_stride):
                card.write(off, val)
            deadline = time.perf_counter() + timeout_s
            while True:
                st = card.read(S.STATUS)
                if not st & S.BUSY and st & (S.DONE | S.ERROR):
                    break
                if time.perf_counter() > deadline:
                    card.write(S.CTRL, S.ABORT)
                    end = time.perf_counter() + 5.0
                    while card.read(S.STATUS) & S.BUSY and time.perf_counter() < end:
                        pass
                    raise RuntimeCallError(f"program did not halt in {timeout_s} s "
                                           f"(STATUS {st:#x}); ABORT written")
            t2 = time.perf_counter()
            wall = t2 - t0
            n = card.read(S.TRACE_COUNT)
            size = 1 << int(seq.get("trace_aw", S.PARAMS["SEQ_TRACE_AW"]))
            first = n - min(n, size)  # the trace wraps: the last `size` entries remain
            words: list[int] = []
            for k in range(first, n):
                card.write(S.TRACE_ADDR, S.TRACE_WORDS * (k % size))
                words += [card.read(S.TRACE_DATA) for _ in range(S.TRACE_WORDS)]
            trace = S.parse_trace(words)
            want = walk.hashes[first:first + len(trace)]
            acc, cnt = card.read(S.HASH_ACC), card.read(S.HASH_COUNT)
            out = {"status": S.status_fields(st), "trace": trace, "wall_s": wall,
                   "load_s": t1 - t0, "run_s": t2 - t1, "loaded": bool(load),
                   "trace_first": first, "calls": card.read(S.CALLS),
                   "cycles": card.read(S.CYCLES) | card.read(S.CYCLES + 4) << 32,
                   "hash_acc": acc, "hash_count": cnt,
                   "hashes_expected": want,
                   "hashes_equal": all(e["hash"] == h for e, h in zip(trace, want, strict=False)
                                       if e["err"] == S.ERR_NONE),  # failed: no hash
                   "chain": chain_check(walk.hashes, acc0, cnt0, acc, cnt,
                                        S.status_fields(st))}
        finally:
            card.regs.clear()  # the shell's words changed behind the runtime's shadow
            if card.read(csr.STATUS) & csr.BUSY:  # a call left running: end it
                sess.soft_reset()
            card.calls_seen = card.read(csr.STATUS) >> csr.CALLS_SHIFT
        for b in self.buffers():
            b.sync_from_device(b.nbytes)
        return out


def chain_check(hashes: list[int], acc0: int, cnt0: int, acc: int, cnt: int,
                status: dict[str, int]) -> dict[str, Any]:
    """op_cfg_hash's chain over a run: ``acc0, cnt0`` (HASH_ACC, HASH_COUNT) before START,
    ``acc, cnt`` after the halt, against the golden walk's ``hashes``. ``equal``: as many
    STARTs hashed as the walk has calls, and the chain continued by exactly their hashes
    (a run that halted early or missed a hash is not equal; ``overrun``: STATUS says a
    hash was lost)."""
    n = (cnt - cnt0) & S.MASK32
    want = S.hash_chain(hashes, acc0)
    return {"before": acc0, "after": acc, "expected": want, "starts_hashed": n,
            "calls": len(hashes), "overrun": bool(status.get("overrun")),
            "equal": (n == len(hashes) and acc == want and not status.get("overrun"))}


class _Memory:
    """The golden program's memory: the program's buffers by base address."""

    def __init__(self, image: list[tuple[int, bytes]]) -> None:
        self.regions = sorted((a, bytearray(b)) for a, b in image)

    def _find(self, addr: int, n: int) -> tuple[bytearray, int]:
        for a, b in self.regions:
            if a <= addr and addr + n <= a + len(b):
                return b, addr - a
        raise RuntimeCallError(f"golden program: [{addr:#x}, +{n}) is in no buffer of the "
                               "program")

    def read(self, addr: int, n: int) -> bytes:
        b, o = self._find(addr, n)
        return bytes(b[o:o + n])

    def write(self, addr: int, data: bytes) -> None:
        b, o = self._find(addr, len(data))
        b[o:o + len(data)] = data


class _At:
    """An operand of a recorded plan read from the golden memory at another address."""

    def __init__(self, mem: _Memory, base: int, view: Any) -> None:
        self.mem, self.base, self.view = mem, base, view
        self.shape, self.dtype = view.shape, view.dtype  # CallPlan.golden_images reads these
        self.layout, self.beat_bytes = view.layout, view.beat_bytes

    def cpu(self) -> np.ndarray:
        v = self.view
        n = lay.nbytes(v.shape, v.dtype, v.layout, v.beat_bytes)
        return lay.unpack(np.frombuffer(self.mem.read(self.base, n), dtype=np.uint8),
                          v.shape, v.dtype, v.layout, v.beat_bytes)


def _golden_at(plan: CallPlan, regs: dict[int, int], mem: _Memory) -> np.ndarray:
    """The plan's golden output with its operands read at the bases ``regs`` names."""
    def base(off: int) -> int:
        return regs.get(off, 0) | regs.get(off + 4, 0) << 32

    views = []
    for spec, v in zip(plan.operand_specs, plan.operand_tensors, strict=True):
        views.append(None if v is None else _At(mem, base(csr.opnd_base(spec["opnd"])), v))
    ev = None
    if plan.engine_views is not None:
        from agentsparse.harness.operator import engines as eng

        ev = []
        for k, row in enumerate(plan.engine_views):
            ev.append([None if v is None else _At(mem, base(eng.table_offset(
                k, spec["opnd"])), v) for spec, v in zip(plan.operand_specs, row, strict=True)])
    at = dataclasses.replace(plan, operand_tensors=views, engine_views=ev)
    y = at.golden()
    if plan.writes and plan.unit.golden_resident is not None:  # a writer's image, for the
        images = at.golden_images()  # calls after it (from the memory before this call)
        for (k, e), blob in images.items():
            mem.write(at.readback_view(k, e).base, blob.tobytes())
    return y
