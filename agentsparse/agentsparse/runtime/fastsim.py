"""The ``fastsim`` backend: the same kernel RTL as ``sim`` (``op_krnl``: shell, unit
select, the unit) under Verilator, driven by a compiled C++ testbench with a C++ port of
the HBM memory model (``harness/operator/fastsim``), no Python in the cycle loop.

It gives the ``sim`` backend's results exactly: the same output bytes, ``busy_cycles``,
every counter (``res_active_cycles`` included), ``sim_cycles`` and resident requests
(the testbench reproduces the cocotb one cycle for cycle, random draws included; the
merge tier compares the two on the default preset and slot, on ``hbm_u280`` with 512-bit
beats, and on an engine array with a soft-reset abort under the stressed write side:
``tests/test_operator_fastsim.py``, ``tests/test_operator_engine_soft_reset.py``;
least-loaded engines nightly), at
0.35 to 0.57 M cycles per second on the full-size reference unit instead of 1.9 to 2.1 k
(monitors on) or 4.7 to 5.3 k (off), measured on a host at load 46 to 52 (operator
README, *Simulation rate*). Everything the ``sim`` backend does around the simulation
(frame sampling, judging against the golden model, the returned array, ``counters()``)
is shared code (``runtime/sim.py``).

Options: those of ``sim`` (``sample_frames``, ``build_dir``, ``seed``, ``timeout_s`` or
``timeout``: the simulation process's wall clock per call, the compile not included; a
call's ``cfg={"timeout_s": ...}`` holds for that call, in a batch too) and

- ``checked``: the protocol rules (V1..V3 on every AXI channel, AXI-Lite and the unit's
  streams; R1..R4 on its request/response port; the C++ twin of ``lib/protocol.py``):
  ``True`` (default) every call, ``False`` none, ``"first"`` the session's first simulated
  call only (each session of an ``open_kernel``: its own first call; a failed one does not
  count, the next is checked). A checked call measured 0 to 45 % slower. ``counters()``
  says per call (``"protocol_checked"``); ``monitor=`` is accepted as a synonym (``sim``'s
  name);
- ``procs``: processes for :meth:`Session.call_many` (default: the CPU count);
- ``max_cycles``: a call that runs longer raises (default: none, only ``timeout_s``).
  Unlike the ``sim`` backend, which stops at 400,000 STATUS polls (about 0.8 M cycles),
  fastsim has no poll limit: real calls are longer (an engine study's dense baseline 3.6
  to 3.7 M cycles a call, the injector's engine calls 3.9 to 11 M), so a call ``sim``
  gives up on may pass here; ``max_cycles=N`` is the opt-in bound.

``Session.call_many(calls)`` runs a list of independent calls over ``procs`` processes on
one compiled model and returns their outputs in order, the same as calling one by one
(the same seeds, so the same cycles); ``counters()["batch"]`` then holds every call's.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .session import CallPlan, RuntimeCallError
from .sim import SimBackend, SimJob


class FastsimBackend(SimBackend):
    name = "fastsim"

    def __init__(self, unit: Any, sample_frames: int | None = None,
                 build_dir: str | Path | None = None, seed: int = 0,
                 checked: bool | str = True, monitor: bool | None = None,
                 timeout: float = 3600, procs: int | None = None,
                 max_cycles: int | None = None,
                 slot_overrides: dict[str, Any] | None = None, soft_reset: bool = False,
                 engines: int | dict[str, Any] | None = None,
                 memory: dict[str, str] | None = None, kernel_units: Any = None,
                 timeout_s: float | None = None) -> None:
        super().__init__(unit, sample_frames=sample_frames, build_dir=build_dir, seed=seed,
                         monitor=False, timeout=timeout, slot_overrides=slot_overrides,
                         soft_reset=soft_reset, engines=engines, memory=memory,
                         kernel_units=kernel_units, timeout_s=timeout_s)
        if monitor is not None:
            checked = bool(monitor)
        if checked not in (True, False, "first"):
            raise ValueError(f"checked={checked!r}: True, False or 'first'")
        self.checked = checked
        self.procs = procs
        self.max_cycles = max_cycles
        self.max_polls = None  # no poll limit (module doc): calls are bounded by max_cycles
        self._first_open = False  # checked="first": that call is being simulated
        self._batch: list[tuple[SimJob, Any]] | None = None
        self._runner_obj: Any = None
        self._batch_procs = 1
        self.last_batch: list[dict[str, Any]] = []
        # calls outside a batch share one runner (one compiled model, one image cache), so
        # an unchanged resident tensor is not written to disk again on every call
        self._seq_runner: Any = None

    def _check_this(self) -> bool:
        """Check this call: every call, or (``"first"``) while no call of this session has
        been simulated without a failure and no checked one is under way."""
        if self.checked == "first" and self.sim_ok == 0 and not self._first_open:
            self._first_open = True
            return True
        return self.checked is True

    def prepare(self, plan: CallPlan) -> SimJob:
        job = super().prepare(plan)
        job.extra["protocol_checked"] = self._check_this()
        return job

    def finish(self, job: SimJob, out: dict[str, Any]) -> dict[str, Any]:
        try:
            return super().finish(job, out)
        finally:
            if job.extra.get("protocol_checked"):
                self._first_open = False  # judged: passed (sim_ok counts it) or failed

    def _runner(self, job: SimJob, procs: int) -> Any:
        from agentsparse.harness.operator import fastsim

        return fastsim.Runner(units=self.units, procs=procs, overrides=self.overrides,
                              extra_sources=job.sources, include_dirs=job.include_dirs,
                              build_dir=self.build_dir, timeout=job.timeout,
                              max_cycles=self.max_cycles, max_polls=self.max_polls,
                              soft_reset=self.soft_reset,
                              engines=self.engines_arg(), memory=self.memory or None)

    def _submit(self, runner: Any, job: SimJob) -> Any:
        return runner.submit(job.mem, [job.call], job.extra["protocol_checked"],
                             timeout=job.timeout)

    def _note(self, job: SimJob, out: dict[str, Any]) -> dict[str, Any]:
        job.extra.update({"sim_wall_s": out.get("wall_s"), "compiled": out.get("compiled"),
                          "memory": out.get("memory"), "procs": out.get("procs")})
        return out

    def simulate(self, job: SimJob) -> dict[str, Any]:
        from agentsparse.harness.operator import fastsim

        ok, why = fastsim.available()
        if not ok:
            return {"ok": None, "skipped": why}
        # a kernel of several sessions' units (runtime.open_kernel) has one runner for all
        holder = self.kernel if self.kernel is not None else self
        attr = "runner" if self.kernel is not None else "_seq_runner"
        r = getattr(holder, attr)
        if r is None or not r.matches(self.units, job.sources, job.include_dirs,
                                      self.max_cycles, max_polls=self.max_polls):
            if r is not None:
                r.close()
            r = self._runner(job, 1)
            setattr(holder, attr, r)
        out = self._note(job, self._submit(r, job).result())
        r.prune()  # keep only this call's images (the next call rewrites what changed)
        return out

    def close(self) -> None:
        if self._seq_runner is not None:
            self._seq_runner.close()
            self._seq_runner = None
        super().close()

    def run(self, plan: CallPlan) -> dict[str, Any]:
        if self._batch is None:
            try:
                return super().run(plan)
            except Exception:
                self._first_open = False  # a call that never reached its judging
                raise
        # deferred: the golden output now; the simulation starts as soon as a process is
        # free, while the caller prepares the next call; judged when the batch ends
        if plan.writes:
            raise RuntimeCallError(f"fastsim: {plan.unit.name} writes its resident memory; "
                                   "its calls run one by one (a batch prepares the next call "
                                   "before the last one's writes are known)")
        job = self.prepare(plan)
        plan.out.host[:job.golden_bytes.size] = job.golden_bytes
        if self._runner_obj is None:
            self._runner_obj = self._runner(job, self._batch_procs)
        self._batch.append((job, self._submit(self._runner_obj, job)))
        return {"host_s": job.host_s}

    @contextmanager
    def batch(self, procs: int | None = None) -> Any:
        """Calls made inside are prepared (memory images snapshotted, golden outputs
        returned) and simulated over ``procs`` processes while the next ones are
        prepared; on leaving, every call is judged and any mismatch raises."""
        from agentsparse.harness.operator import fastsim

        if self._batch is not None:
            raise RuntimeCallError("fastsim: batches do not nest")
        ok, why = fastsim.available()
        if not ok:
            raise RuntimeCallError(f"fastsim backend unavailable: {why}")
        self._batch, self._runner_obj = [], None
        self._batch_procs = procs or self.procs or os.cpu_count() or 1
        t0 = time.perf_counter()
        try:
            yield self
            jobs = self._batch
            outs = [self._note(j, f.result()) for j, f in jobs]
        except Exception:
            self._first_open = False
            raise
        finally:
            if self._runner_obj is not None:
                self._runner_obj.close()
            self._batch, self._runner_obj = None, None
        wall = time.perf_counter() - t0
        rows = []
        for (j, _), o in zip(jobs, outs, strict=True):
            timing = self.finish(j, o)
            rows.append({**self.last, **timing})
        self.last_batch = rows
        if rows:
            self.last = {**rows[-1], "batch": rows, "batch_wall_s": wall}

    def read_back(self, plan: CallPlan) -> dict[str, bytes]:
        if self._batch is not None:
            raise RuntimeCallError("fastsim: readback inside a batch (calls are judged when "
                                   "it ends); call one by one")
        return super().read_back(plan)

    def counters(self) -> dict[str, Any]:
        return dict(self.last)
