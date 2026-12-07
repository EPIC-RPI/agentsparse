"""The ``sim`` backend: the unit's RTL in the operator kernel (the bitstream's RTL) under
cocotb + Verilator against the calibrated HBM model, one simulation per call.

Slow (2.5 to 2.8 k cycles per second with the protocol monitors on, 6.5 to 7 k with them
off, measured at 64 x 128 and at full size on the reference unit, because the testbench
and the three memory models are Python; the first call compiles the kernel, about 25 s,
cached afterwards by content), so it is meant for a few frames: ``sample_frames=N``
simulates N frames of each call (seeded choice, in order) and takes the others from the
golden model; every simulated frame is compared with the golden model exactly, and a
mismatch raises naming the frame and the first differing output. The returned array
equals the golden model's (and the simulated frames are proven equal). The ``fastsim``
backend (``runtime/fastsim.py``) runs the same kernel with a compiled testbench and gives
the same cycles and counters 100 to 290 times faster (operator README, *Simulation
rate*).

Options: ``sample_frames`` (default: all frames), ``build_dir`` (default: a directory
under the system temp dir, reused by the session), ``seed`` (frame choice), ``monitor``
(protocol monitors, default on), ``timeout_s`` (seconds per call, default 3600; the
card's name; ``timeout`` is the same option; a call's ``cfg={"timeout_s": ...}`` sets it
for that call; fractions count; here the limit is the simulation's wall clock, the
kernel's first compile included, and a call that hits it raises saying it timed out; a
call also fails after 400,000 STATUS polls, about 0.8 M cycles), ``soft_reset`` (the
kernel with ``op_soft_reset``; without it ``soft_reset()`` raises, as on a card built
without it), ``engines``
(the unit as an engine array: ``N`` or ``{"n": N, "pcs": [...]}``, the kernel
``harness/operator/engines.py`` builds; the session places engine k's resident operands
on ``HBM[pcs[k]]`` and writes the per-engine operand tables; a pcs entry 32 or 33 is a DDR
bank), ``memory`` (shell masters bound elsewhere, ``{"res": "DDR[0]"}``: the kernel
``asp deploy build --bind`` links; ``harness/operator/memory_plan.py``).
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.harness.operator import kernel
from agentsparse.harness.operator.model import csr, shell

from . import layout as lay
from .hostmem import SHARED
from .session import Backend, Buffer, CallPlan, RuntimeCallError, call_timeout, no_soft_reset


@dataclass
class SimJob:
    """One call prepared for a simulation: the memory image, the call's registers and
    what judging it needs (the selected frames, the expected bytes, the golden output)."""

    plan: CallPlan
    sel: list[int]
    mem: list[tuple[int, bytes]]
    call: dict[str, Any]
    stream: bytes
    want: bytes
    cap: int
    golden_bytes: np.ndarray
    sources: list[Any]
    include_dirs: list[Any]
    timeout: float
    host_s: float
    extra: dict[str, Any] = field(default_factory=dict)
    # resident buffers whose simulated memory is copied back after the call (a unit that
    # writes its resident memory: the next call reads what it wrote, as on the card)
    keep: list[tuple[Buffer, int]] = field(default_factory=list)


def engine_spec(unit: Any, engines: int | dict[str, Any] | None,
                shell: list[int] | None = None) -> dict[str, Any] | None:
    """``{"n", "pcs"}`` of an engine array of ``unit`` (``engines``: N or ``{"n", "pcs"}``;
    the pseudo-channels default to ``harness/operator/engines.py``'s, 8 + k)."""
    if not engines:
        return None
    from agentsparse.harness.operator import engines as eng

    n, pcs = (engines, []) if isinstance(engines, int) else (
        int(engines["n"]), list(engines.get("pcs") or []))
    dispatch = "rotation" if isinstance(engines, int) else str(
        engines.get("dispatch") or "rotation")
    if unit.name in kernel.BUILTIN_UNITS and unit.name == kernel.BASELINE:
        raise ValueError("the baseline unit cannot be an engine array")
    spec = eng.EngineSpec(unit.name, n, 1, pcs, dispatch=dispatch,
                          **({"shell": tuple(shell)} if shell else {}))
    out: dict[str, Any] = {"n": spec.n, "pcs": list(spec.pcs)}
    if dispatch != "rotation":
        out["dispatch"] = dispatch
    if shell:  # the shell's masters moved (memory=): the kernel build needs to know
        out["shell"] = list(shell)
    return out


def _port_channels(memory: dict[str, str], spec: dict[str, Any] | None,
                   slot_overrides: dict[str, Any] | None) -> dict[str, list[int]] | None:
    """What each master reaches when ``memory`` binds a shell master elsewhere (None: the
    default binding, the session's placement as before)."""
    if not memory:
        return None
    from agentsparse.harness.operator import memory_plan
    from agentsparse.harness.operator import units as op_units

    p = op_units.slot_params(slot_overrides)
    bad = sorted(set(memory) - set(memory_plan.SHELL_PORTS))
    if bad:
        raise ValueError(f"memory={memory}: {bad} are not shell masters (an engine's channel "
                         "is its engines= pcs entry)")
    return memory_plan.port_channels({"memory": memory, "engines": spec or {}}, p)


class KernelUnits:
    """The units of one simulated kernel that several sessions call (``runtime.
    open_kernel``): every call of any of them simulates the same kernel, ``op_krnl``
    with ``op_passthrough`` and these units in this order (``UNIT_SEL``), compiled once
    from every unit's sources at its session's parameters, with one include directory for
    all of them (``harness/operator/headers.py``: two studies' ``params.svh``). The call
    count is the kernel's (a call's ``index``)."""

    def __init__(self, units: list[Any], params: dict[str, dict[str, Any]],
                 build_dir: Path, slot_overrides: dict[str, Any] | None = None) -> None:
        self.units = [u for u in units if u.name != kernel.BASELINE]
        self.names = [kernel.BASELINE] + [u.name for u in self.units]
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"a kernel holds a unit once: {self.names}")
        self.params = {u.name: u.params(params.get(u.name)) for u in self.units}
        self.build_dir = Path(build_dir)
        self.overrides = slot_overrides
        self.calls = 0
        self.runner: Any = None  # fastsim: one runner (one compiled model) for every session
        self._inputs: tuple[list[Any], list[Any]] | None = None

    def build_inputs(self, soft_reset: bool, engine_spec: Any) -> tuple[list[Any], list[Any]]:
        """``(sources, include dirs)`` of the kernel's units: each unit's RTL at its
        session's parameters, its property files, the shell's property files, and the
        merged include directory (computed once)."""
        if self._inputs is not None:
            return self._inputs
        from agentsparse.harness.operator import headers
        from agentsparse.harness.operator.model import config as slot_config
        from agentsparse.verify import prove

        sources: list[Any] = []
        groups = []
        for u in self.units:
            if u.name in kernel.BUILTIN_UNITS:
                continue
            own = list(u.sources_for(self.params[u.name]))
            sources += [s for s in own if s not in sources]
            sources += [p for p in prove.sim_sources(own, root=u.root) if p not in sources]
            incs = (u.headers(self.build_dir / "unit_gen" / u.name, self.params[u.name])
                    if u.headers else u.include_dirs)
            label = f"{u.name} ({u.root})" if u.root is not None else u.name
            groups.append((label, [Path(i) for i in incs], [Path(s) for s in own]))
        sources += [p for p in kernel.sim_props(list(sources), soft_reset, engine_spec)
                    if p not in sources]
        shell = self.build_dir / "kernel_inc" / "shell"
        slot_config.emit(shell, self.overrides)
        incs = headers.merge(self.build_dir / "kernel_inc" / "units", groups, shell=shell)
        self._inputs = (sources, list(incs))
        return self._inputs

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None


class SimBackend(Backend):
    name = "sim"

    def __init__(self, unit: Any, sample_frames: int | None = None,
                 build_dir: str | Path | None = None, seed: int = 0, monitor: bool = True,
                 timeout: float = 3600, slot_overrides: dict[str, Any] | None = None,
                 soft_reset: bool = False, engines: int | dict[str, Any] | None = None,
                 memory: dict[str, str] | None = None,
                 kernel_units: KernelUnits | None = None,
                 timeout_s: float | None = None) -> None:
        if timeout_s is not None:  # the card's name for the same limit
            timeout = timeout_s
        timeout = call_timeout({}, timeout)
        self.unit = unit
        # several units in one kernel (runtime.open_kernel): this session calls one of them
        self.kernel = kernel_units
        if kernel_units is not None:
            if engines:
                raise ValueError("an engine array in a kernel of several sessions' units is "
                                 "not built (open_kernel takes no engines=)")
            if unit.name not in kernel_units.names:
                raise ValueError(f"{unit.name} is not a unit of the kernel {kernel_units.names}")
            build_dir = kernel_units.build_dir
        # shell masters bound elsewhere (as a kernel linked with --bind): the session
        # places operands on what each master reaches, a DDR master gets the DDR model
        self.memory = dict(memory or {})
        shell_pc = _port_channels(self.memory, None, slot_overrides)
        self.engine_spec = engine_spec(unit, engines, sorted(
            {c for v in shell_pc.values() for c in v}) if shell_pc else None)
        self.port_channels = _port_channels(self.memory, self.engine_spec, slot_overrides)
        self.sample = sample_frames
        self.build_dir = Path(build_dir or tempfile.mkdtemp(prefix=f"asp_rt_{self.name}_"))
        self.rng = np.random.default_rng(seed)
        # the memory model's seed, the same for every call: a call's cycles depend on the
        # call, not on how many calls the session made before it
        self.mem_seed = int(seed)
        self.monitor, self.timeout = monitor, timeout
        self.overrides = slot_overrides
        self.soft_reset = soft_reset  # simulate the kernel built with op_soft_reset
        self.arena = SHARED
        self.device = SHARED  # sessions of this process share the host stand-in
        self.units = (list(kernel_units.names) if kernel_units is not None else
                      [kernel.BASELINE] + ([] if unit.name == kernel.BASELINE else [unit.name]))
        self.last: dict[str, Any] = {}
        self.sim_calls = 0
        # calls of this session simulated and judged without a failure (checked="first":
        # each session's first one is checked, whichever kernel it shares)
        self.sim_ok = 0

    def alloc(self, nbytes: int, channel: int) -> Buffer:
        return self.arena.alloc(nbytes, channel)

    def _frames(self, frames: int) -> list[int]:
        if self.sample is None or self.sample >= frames:
            return list(range(frames))
        return sorted(int(i) for i in self.rng.choice(frames, self.sample, replace=False))

    def prepare(self, plan: CallPlan) -> SimJob:
        """The call's memory image and registers (operands as they are in memory now), the
        memory model's seed (the session's ``seed``, the same for every call: before a fix it
        was the backend's call count, so a call's cycles moved with its position in the
        session), its index in the session, and what judging it needs."""
        t0 = time.perf_counter()
        bb = plan.p["BEAT_BYTES"]
        y = plan.golden()
        ofb = plan.out_frame_bytes
        golden_bytes = np.zeros(plan.frames * ofb, dtype=np.uint8)
        lay.pack_into(golden_bytes, y, plan.unit.out["layout"], bb)
        sel = self._frames(plan.frames)
        if plan.engine_tables is not None and len(sel) != plan.frames:
            raise RuntimeCallError("an engine array simulates every frame of a call (frame f "
                                   "runs on engine f mod N): no sample_frames")
        stream_buf, _ = plan.entries[0]
        fb = plan.frame_bytes
        mem: list[tuple[int, bytes]] = []
        stream = b""
        operands: list[tuple[int, int]] = []
        for k, (buf, n) in enumerate(plan.entries):
            if buf is None:
                operands.append((0, 0))
                continue
            if k == 0:
                rows = stream_buf.host[:plan.frames * fb].reshape(plan.frames, fb)
                blob = stream = rows[sel].tobytes() if sel else b""
                n = len(blob)
            else:
                blob = buf.host[:n].tobytes()
            if blob:
                mem.append((buf.address, blob))
            operands.append((buf.address, n))
        want = golden_bytes.reshape(plan.frames, ofb)[sel].tobytes() if sel else b""
        cap = plan.out_region_bytes(len(sel))  # as the card programs it: len(want)
        mem.append((plan.out.address, bytes(max(cap, bb))))
        regs = csr.call_registers(
            unit_index=self.units.index(plan.unit.name), frames=len(sel), frame_bytes=fb,
            cfg_user=plan.cfg_user, out_base=plan.out.address, out_bytes=cap,
            operands=operands)
        if plan.engine_tables is not None:  # engine k's operands, on its pseudo-channel
            from agentsparse.harness.operator import engines as eng

            for table in plan.engine_tables:
                mem += [(b.address, b.host[:n].tobytes()) for b, n in table if b is not None]
            regs.update(eng.table_registers(
                [[(b.address if b is not None else 0, n) for b, n in t]
                 for t in plan.engine_tables]))
        call = {"regs": regs, "out_base": plan.out.address, "out_bytes": cap,
                "seed": self.mem_seed,
                "index": self.sim_calls if self.kernel is None else self.kernel.calls}
        if plan.writes and len(sel) != plan.frames:
            raise RuntimeCallError(f"{plan.unit.name} writes its resident memory: every frame "
                                   "of the call is simulated (no sample_frames), so the "
                                   "operands hold the whole call's writes afterwards")
        if plan.readback:  # resident ranges the kernel's memory returns after the call
            if len(sel) != plan.frames:
                raise RuntimeCallError("readback needs every frame of the call simulated "
                                       "(no sample_frames): the image is the whole call's")
            call["readback"] = [[a, n] for _, a, n in plan.readback_ranges()]
        keep: list[tuple[Buffer, int]] = []
        if plan.writes:  # every resident buffer comes back after the call (writes persist)
            seen: set[int] = set()
            for _k, _e, v in plan.resident_views():
                if id(v.buf) not in seen:
                    seen.add(id(v.buf))
                    keep.append((v.buf, v.nbytes))
            call.setdefault("readback", []).extend([b.address, n] for b, n in keep)
        self.sim_calls += 1
        if self.kernel is not None:  # every unit of the kernel, each at its session's params
            self.kernel.calls += 1
            sources, incs = self.kernel.build_inputs(self.soft_reset, self.engine_spec)
            sources = list(sources)
        else:
            # the unit's RTL at this call's parameters (an hls study: the point's generated RTL)
            sources = (plan.unit.sources_for(plan.unit_params)
                       if plan.unit.name not in kernel.BUILTIN_UNITS else [])
            if sources:  # the unit's property files (its study's and the library's), bound
                from agentsparse.verify import prove  # in as live assertions in the kernel

                sources += [p for p in prove.sim_sources(sources, root=plan.unit.root)
                            if p not in sources]
            sources += [p for p in kernel.sim_props(list(sources), self.soft_reset,
                                                    self.engine_spec) if p not in sources]
            incs = (plan.unit.headers(self.build_dir / "unit_gen", plan.unit_params)
                    if plan.unit.headers else plan.unit.include_dirs)
        return SimJob(plan=plan, sel=sel, mem=mem, call=call, stream=stream, want=want,
                      cap=cap, golden_bytes=golden_bytes, sources=sources,
                      include_dirs=list(incs),
                      timeout=call_timeout(plan.cfg, self.timeout),
                      host_s=time.perf_counter() - t0, keep=keep)

    def simulate(self, job: SimJob) -> dict[str, Any]:
        from agentsparse.harness.operator.sim.run import simulate

        return simulate(units=self.units, mem=job.mem, calls=[job.call],
                        overrides=self.overrides, extra_sources=job.sources,
                        include_dirs=job.include_dirs, build_dir=self.build_dir,
                        monitor=self.monitor, timeout=job.timeout,
                        soft_reset=self.soft_reset, engines=self.engines_arg(),
                        memory=self.memory or None)

    def engines_arg(self) -> dict[str, Any] | None:
        """The kernel's engine array for the simulators (``{unit: {"n", "pcs"}}``)."""
        e = self.engine_spec
        return {self.unit.name: dict(e)} if e else None

    def run(self, plan: CallPlan) -> dict[str, Any]:
        job = self.prepare(plan)
        t1 = time.perf_counter()
        out = self.simulate(job)
        sim_s = time.perf_counter() - t1
        timing = self.finish(job, out)
        return {"host_s": job.host_s, "sim_s": sim_s, **timing}

    def finish(self, job: SimJob, out: dict[str, Any]) -> dict[str, Any]:
        """Judge the simulated call against the golden model (raises on a mismatch), keep
        its counters, write the golden output into the output buffer."""
        plan = job.plan
        ofb = plan.out_frame_bytes
        if out.get("ok") is None:
            raise RuntimeCallError(f"{self.name} backend unavailable: {out.get('skipped')}")
        if not out.get("results"):
            raise RuntimeCallError(f"simulation of {plan.unit.name} failed: {failure(out)}")
        r = out["results"][0]
        call = shell.Call(unit=plan.unit.name, frames=len(job.sel),
                          frame_bytes=plan.frame_bytes, cfg_user=plan.cfg_user,
                          stream=job.stream, expected=job.want, out_bytes=job.cap)
        verdict = shell.judge(call, r, plan.p, r["written"])
        got_rb = list(r.get("readback") or [])
        n_rb = len(plan.readback)
        self._readback = {label: bytes(b) for (label, _, _), b in
                          zip(plan.readback_ranges(), got_rb[:n_rb], strict=False)}
        if job.keep:  # the written memory into the operands (also when the call is wrong:
            # card memory would hold it too)
            back = got_rb[n_rb:]
            if len(back) != len(job.keep):
                raise RuntimeCallError(f"{self.name}: the simulation returned {len(back)} of "
                                       f"{len(job.keep)} resident images after the call")
            for (buf, n), blob in zip(job.keep, back, strict=True):
                buf.host[:n] = np.frombuffer(bytes(blob), dtype=np.uint8)[:n]
        self.last = {"counters": r["counters"], "checksum": r["checksum"],
                     "result": r["result"], "frames_simulated": job.sel,
                     "sim_cycles": r["sim_cycles"], "bit_exact": verdict["bit_exact"],
                     # fastsim: per output frame [end cycle from the unit's start,
                     # requests, requested beats, delivered beats, input-end cycle]
                     "frames": r.get("frames"),
                     "kernel_s_simulated": True,
                     "clk_mhz": plan.p["CLK_MHZ"], **job.extra}
        if self.engine_spec:  # per engine, as the card's counters() gives them
            from agentsparse.harness.operator import engines as eng

            self.last["engines"] = eng.engine_counters(r["counters"], self.engine_spec["n"])
        if not verdict["bit_exact"] or not out["ok"]:
            detail = "; ".join(verdict["mismatches"]) or "simulation reported a failure"
            got, want = r["written"], job.want
            for i, f in enumerate(job.sel):
                a, b = got[i * ofb:(i + 1) * ofb], want[i * ofb:(i + 1) * ofb]
                if a != b:
                    yb = np.frombuffer(a.ljust(ofb, b"\0"), dtype=plan.out_dtype)
                    yw = np.frombuffer(b, dtype=plan.out_dtype)
                    j = int(np.nonzero(yb != yw)[0][0])
                    detail += (f"; frame {f}: output {j} is {yb[j]} in simulation, "
                               f"{yw[j]} in the golden model")
                    break
            raise RuntimeCallError(f"sim mismatch in {plan.unit.name}: {detail}")
        self.sim_ok += 1
        plan.out.host[:job.golden_bytes.size] = job.golden_bytes
        # kernel_s here is simulated time (busy cycles at the kernel clock), not a wall
        # clock; counters() says so ("kernel_s_simulated": True)
        return {"kernel_s": r["counters"]["busy_cycles"] / (plan.p["CLK_MHZ"] * 1e6)}

    def counters(self) -> dict[str, Any]:
        return dict(self.last)

    def read_back(self, plan: CallPlan) -> dict[str, bytes]:
        """The ranges as the simulated kernel's memory held them after the call."""
        got = getattr(self, "_readback", {})
        missing = [r[0] for r in plan.readback if r[0] not in got]
        if missing:
            raise RuntimeCallError(f"{self.name}: the simulation returned no read-back of "
                                   f"{missing}")
        return {r[0]: got[r[0]] for r in plan.readback}

    def reset_unit(self) -> dict[str, Any]:
        """Soft reset between calls: a simulated call starts from a reset kernel anyway (one
        simulation per call), so there is no state to clear; the abort itself is proven in
        the kernel simulation (``sim.run.simulate(..., soft_reset=True)``, a call's
        ``abort_after``). A session opened without ``soft_reset=True`` simulates a kernel
        without it and raises, as the card does on such a bitstream."""
        if not self.soft_reset:
            raise RuntimeCallError(no_soft_reset(f"the {self.name} kernel of {self.unit.name} "
                                                 "(opened without soft_reset=True)"))
        return {"soft_reset": "nothing to clear: every simulated call starts from reset"}


def failure(out: dict[str, Any]) -> str:
    """What a simulation that returned no results says: its error (a timeout among them),
    then the tail of its log; never empty."""
    v = out.get("verdict") or {}
    parts = [str(x).strip() for x in (out.get("error"), v.get("error"), v.get("log_tail"),
                                       out.get("log_tail")) if x]
    seen: list[str] = []
    for x in parts:
        if x and not any(x in y for y in seen):
            seen.append(x)
    return "\n".join(seen) or f"no results and no message (ok={out.get('ok')})"
