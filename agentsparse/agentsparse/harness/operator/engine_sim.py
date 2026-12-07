"""One call of an engine-array kernel in simulation (``fastsim`` or ``sim``), judged frame
by frame against the unit's golden model (``engines.py``).

    from agentsparse.harness.operator import engine_sim
    out = engine_sim.run("<study>::op_spa", n=4, frames=x, images=[[img0], ..., [img3]])

Frame f of ``frames`` runs on engine f mod n against that engine's resident operands
(``images[k]``, in the unit's signature order); each engine's operands sit on its own
pseudo-channel (``pcs``, default 8 + k: card addresses ``pc << 28``), the stream at 0 and
the output on pseudo-channel 2, as the runtime's default placement. :func:`workload`
builds such a call from the unit's own ``workload(point, params)`` hook, one image per
engine.

The result has the shell's ``counters`` (``busy_cycles`` and the feeder's), ``engines``
(per engine: requests, beats delivered, active cycles, the largest number of bursts in
flight, beats per active cycle), the per-frame timeline, ``bit_exact`` (every output
frame equal to the golden one, the shell's own checks passed) and the frames that
differ.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.runtime import layout as lay

from . import engines as eng
from . import kernel, memory_plan
from . import units as op_units
from .model import config, csr, shell

PC_BYTES = memory_plan.HBM_PC_BYTES  # one HBM pseudo-channel of the U280 (256 MiB)
IN_BASE = 0
OUT_BASE = 2 * PC_BYTES
ALIGN = 4096


def _unit(unit: Any) -> op_units.OperatorUnit:
    return unit if isinstance(unit, op_units.OperatorUnit) else op_units.get(str(unit))


def _operands(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ops = spec["operands"]
    return ([o for o in ops if o["role"] == "stream"], [o for o in ops if o["role"] != "stream"])


def workload(unit: Any, n: int, point: dict[str, Any], params: dict[str, Any] | None = None,
             same: bool = False) -> dict[str, Any]:
    """A call of ``point["frames"]`` frames for ``n`` engines from the unit's workload hook:
    engine k's image and frames from the point at seed ``seed + 7919 k``; frame f is engine
    f mod n's next frame. ``same``: the point's own frames in their order, every engine
    holding a copy of its one image (the same work as the call on one engine, for
    comparing engine counts)."""
    u = _unit(unit)
    up = u.params(params)
    if u.workload is None:
        raise ValueError(f"{u.name} has no workload hook")
    total = int(point.get("frames", 4))
    if same:
        w = u.workload(point, up)
        ops = list(w["operands"] if isinstance(w, dict) else w.operands)
        return {"frames": np.asarray(ops[0]), "images": [ops[1:]] * n, "params": up}
    per = [c for c in eng.frame_counts(total, n)]
    xs, images = [], []
    for k in range(n):
        pt = {**point, "seed": int(point.get("seed", 0)) + 7919 * k,
              "frames": max(per[k], 1)}
        w = u.workload(pt, up)
        ops = list(w["operands"] if isinstance(w, dict) else w.operands)
        xs.append(np.asarray(ops[0]))
        images.append(ops[1:])
    rows = [xs[f % n][f // n] for f in range(total)]
    x = np.stack(rows) if rows else xs[0][:0]
    return {"frames": x, "images": images, "params": up}


def run(unit: Any, n: int, frames: np.ndarray, images: list[list[Any]], *,
        params: dict[str, Any] | None = None, pcs: list[int] | None = None,
        backend: str = "fastsim", build_dir: str | Path | None = None, seed: int = 0,
        checked: bool = True, timeout: int = 3600, max_cycles: int | None = None,
        properties: bool = True, dispatch: str = "rotation", obuf: int = 256,
        memory: dict[str, str] | None = None, soft_reset: bool = False,
        in_channel: int | None = None) -> dict[str, Any]:
    """Simulate one call of ``unit`` x ``n`` engines (see the module docstring).
    ``dispatch="least-loaded"``: each frame on the lowest idle engine (``engines.py``);
    every engine must then hold the same operands (``images`` all equal), since a frame
    may run on any of them; ``obuf``: output beats buffered per engine (at least one
    output frame, or the engines finish in input order and the dispatch is a rotation).
    ``memory``: the shell's masters bound elsewhere (``memory_plan.py``, as ``asp deploy
    build --bind``): the stream and the output then sit on the channels ``in`` and ``out``
    reach, and engines may use the channels the shell no longer does. ``soft_reset``:
    the kernel with ``op_soft_reset`` (and a gate per engine). ``in_channel``: put the
    stream on that channel instead (a test of what a master may reach)."""
    u = _unit(unit)
    up = u.params(params)
    p = config.params()
    bb = p["BEAT_BYTES"]
    stream_ops, res_ops = _operands(u.signature)
    if len(stream_ops) != 1 or stream_ops[0]["opnd"] != 0:
        raise ValueError(f"{u.name}: one stream operand at entry 0 expected")
    if len(images) != n:
        raise ValueError(f"{n} engines need {n} operand lists, got {len(images)}")
    if dispatch == "least-loaded" and any(
            not all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                    zip(images[0], im, strict=True)) for im in images[1:]):
        raise ValueError("least-loaded dispatch puts a frame on any engine: every engine "
                         "must hold the same resident operands (replicate the image)")
    pcs = list(pcs or [eng.DEFAULT_FIRST_PC + k for k in range(n)])
    in_base, out_base, shell_ch = IN_BASE, OUT_BASE, None
    if memory:
        ports = memory_plan.port_channels({"memory": memory}, p)
        in_base = memory_plan.sim_base(ports["in"][0])
        out_ch = [c for c in ports["out"] if c != ports["in"][0]] or ports["out"]
        out_base = memory_plan.sim_base(out_ch[0]) + (0 if out_ch[0] != ports["in"][0]
                                                       else PC_BYTES // 2)
        shell_ch = sorted({c for v in ports.values() for c in v})
    if in_channel is not None:
        in_base = memory_plan.sim_base(in_channel) + PC_BYTES // 4
    x = np.asarray(frames, dtype=np.dtype(stream_ops[0]["dtype"].split("|")[0]))
    nf = int(x.shape[0])
    fb = lay.row_bytes(tuple(x.shape), x.dtype, "row", bb)
    stream = lay.to_bytes(x, "row", bb)
    y = eng.per_engine_golden(u.golden, x, images, n, **up)
    out_spec = u.out
    ofb = lay.row_bytes(tuple(y.shape), y.dtype, out_spec["layout"], bb) if nf else bb
    expected = lay.to_bytes(y, out_spec["layout"], bb) if nf else b""
    mem: list[tuple[int, bytes]] = [(in_base, stream or bytes(bb)),
                                    (out_base, bytes(max(len(expected), bb)))]
    tables, bases = [], []
    nxt: dict[int, int] = {}  # next free address per channel (a DDR bank serves several)
    for k in range(n):
        addr, entries, kb = nxt.get(pcs[k], memory_plan.sim_base(pcs[k])), [(0, 0)] * 3, []
        for o, a in zip(res_ops, images[k], strict=True):
            if a is None:
                continue
            blob = lay.to_bytes(np.asarray(a, dtype=np.dtype(o["dtype"].split("|")[0])),
                                o["layout"], bb)
            mem.append((addr, blob))
            entries[int(o["opnd"]) - 1] = (addr, len(blob))
            kb.append(addr)
            addr += -(-len(blob) // ALIGN) * ALIGN
        nxt[pcs[k]] = addr
        tables.append(entries)
        bases.append(kb)
    present = {o["name"] for o in u.signature["operands"]}
    cfg_user = int(u.cfg_user(up, p, present))
    units_ = [kernel.BASELINE, u.name]
    regs = csr.call_registers(unit_index=1, frames=nf, frame_bytes=fb, cfg_user=cfg_user,
                              out_base=out_base, out_bytes=len(expected),
                              operands=[(in_base, len(stream)), (0, 0), (0, 0), (0, 0)])
    regs.update(eng.table_registers(tables))
    call = {"regs": regs, "out_base": out_base, "out_bytes": len(expected), "seed": seed}
    sources = [] if u.name in kernel.BUILTIN_UNITS else u.sources_for(up)
    if sources and properties:
        from agentsparse.verify import prove

        sources += [s for s in prove.sim_sources(sources, root=u.root) if s not in sources]
    if properties:  # the harness's own modules' property files (op_rd_probe, the gate)
        sources += [s for s in kernel.sim_props(u.sources_for(up), soft_reset, n)
                    if s not in sources]
    root = Path(build_dir) if build_dir else None
    incs = (u.headers((root or Path(".")) / "unit_gen", up) if u.headers else u.include_dirs)
    spec_in = {u.name: {"n": n, "pcs": pcs, "dispatch": dispatch, "obuf": obuf,
                        **({"shell": shell_ch} if shell_ch else {})}}
    if backend == "fastsim":
        from . import fastsim

        out = fastsim.simulate(units=units_, mem=mem, calls=[call], extra_sources=sources,
                               include_dirs=list(incs), build_dir=build_dir, checked=checked,
                               timeout=timeout, max_cycles=max_cycles, engines=spec_in,
                               memory=memory, soft_reset=soft_reset)
    elif backend == "sim":
        from .sim.run import simulate

        out = simulate(units=units_, mem=mem, calls=[call], extra_sources=sources,
                       include_dirs=list(incs), build_dir=build_dir, monitor=checked,
                       timeout=timeout, engines=spec_in, memory=memory,
                       soft_reset=soft_reset)
    else:
        raise ValueError(f"backend {backend!r}: fastsim or sim")
    if out.get("ok") is None:
        return {"ok": None, "skipped": out.get("skipped")}
    if not out.get("results"):
        tail = (out.get("verdict") or {}).get("log_tail", "") or out.get("log_tail", "")
        return {"ok": False, "bit_exact": False, "error": tail or out.get("error")}
    r = out["results"][0]
    written = r["written"]
    c = shell.Call(unit=u.name, frames=nf, frame_bytes=fb, cfg_user=cfg_user, stream=stream,
                   expected=expected, out_bytes=len(expected))
    verdict = shell.judge(c, r, p, written)
    bad = [f for f in range(nf)
           if written[f * ofb:(f + 1) * ofb] != expected[f * ofb:(f + 1) * ofb]]
    per = eng.decode_counters(r["counters"], n)
    for e in per:
        e["beats_per_active_cycle"] = (round(e["res_beats_delivered"] / e["res_active_cycles"], 4)
                                       if e["res_active_cycles"] else None)
    busy = int(r["counters"]["busy_cycles"])
    return {"ok": bool(out.get("ok")) and verdict["bit_exact"] and not bad,
            "bit_exact": verdict["bit_exact"] and not bad, "mismatched_frames": bad,
            "mismatches": verdict["mismatches"], "frames": nf, "engines": per, "n": n,
            "pcs": pcs, "busy_cycles": busy,
            "cycles_per_frame": round(busy / nf, 1) if nf else None,
            "counters": {k: v for k, v in r["counters"].items() if not k.startswith("e")},
            "timeline": r.get("frames"), "ar_ports": r.get("ar_ports"),
            "warnings": eng.check_image_channels(
                eng.EngineSpec(u.name, n, 1, pcs,
                               **({"shell": tuple(shell_ch)} if shell_ch else {})),
                bases, PC_BYTES),
            "backend": backend, "dispatch": dispatch, "wall_s": out.get("wall_s"),
            "build_dir": out.get("build_dir")}
