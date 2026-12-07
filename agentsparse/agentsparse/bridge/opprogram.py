"""The ``operator-program`` capture (version 1.0): a recorded sequencer program
(``runtime/program.py``) on disk, so it can be run again (fastsim, the card) and judged
without the process that recorded it. A pair of files beside each other, NumPy only:

- ``<stem>.program.json``: the manifest. ``units`` (the kernel's unit list, its
  UNIT_SEL order), ``n_eng``, ``buffers`` (``name``, ``address``, ``channel``, ``bytes``),
  ``calls`` in program order (``unit``, ``frames``, ``frame_bytes``, ``cfg_user``,
  ``operands``: per operand-table entry a buffer name and bytes or ``null``, ``out``:
  buffer and capacity, ``engine_tables``, ``bind``, ``expected`` RESULT bytes,
  ``source``: where its frames came from, e.g. ``{"capture": "<operator-frames stem>",
  "call": k, "frame": i}``, so ``asp bridge frames check`` still judges one invocation),
  ``loop`` (``n_tokens``, ``entry``, ``v_init``, ``v_stride``), ``records`` (the compiled
  program, eight 32-bit words each) and ``table`` (operand-table entries), and the golden
  program's ``hashes`` (one per START) and ``hash_acc``;
- ``<stem>.program.npz``: ``buffer.<name>`` (each buffer's bytes before the program),
  ``expected.<k>`` (executed call k's output region in the golden program when call k
  was over, so each call is judged on its own even when a later one writes the same
  bytes; captures written before 2026-11-24 hold the regions after the whole program,
  which differ only for such programs).

:func:`write` from a compiled :class:`~agentsparse.runtime.program.Program`, :func:`read`
validates and returns :class:`OperatorProgram`, whose :meth:`~OperatorProgram.image`,
:meth:`~OperatorProgram.records` and :meth:`~OperatorProgram.writes` are what a run needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import BridgeError

FORMAT, VERSION = "operator-program", "1.0"
MANIFEST, ARRAYS = ".program.json", ".program.npz"


def paths(stem: str | Path) -> tuple[Path, Path]:
    s = str(stem)
    for suffix in (MANIFEST, ARRAYS):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return Path(s + MANIFEST), Path(s + ARRAYS)


@dataclass
class OperatorProgram:
    manifest: dict[str, Any]
    arrays: dict[str, np.ndarray] = field(repr=False)
    path: Path | None = None

    @property
    def units(self) -> list[str]:
        return list(self.manifest["units"])

    def image(self) -> list[tuple[int, bytes]]:
        """The memory image the program starts from: every buffer at its address."""
        return [(int(b["address"]), self.arrays[f"buffer.{b['name']}"].tobytes())
                for b in self.manifest["buffers"]]

    def records(self) -> list[Any]:
        from agentsparse.harness.operator.model import seq

        return [seq.decode(w) for w in self.manifest["records"]]

    def table(self) -> list[tuple[int, int]]:
        return [(int(a), int(n)) for a, n in self.manifest["table"]]

    def writes(self) -> list[tuple[int, int]]:
        """The host's register writes that load and START the program."""
        from agentsparse.harness.operator.model import seq

        lp = self.manifest["loop"]
        return seq.program_writes(self.records(), self.table()) + seq.start_writes(
            lp["n_tokens"], lp["entry"], lp["v_init"], lp["v_stride"])

    def expected(self) -> list[bytes]:
        n = sum(1 for k in self.arrays if k.startswith("expected."))
        return [self.arrays[f"expected.{k}"].tobytes() for k in range(n)]


def validate(manifest: dict[str, Any], arrays: dict[str, Any]) -> list[str]:
    """What is wrong with a capture (empty: nothing)."""
    from agentsparse.harness.operator.model import seq

    why = []
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        why.append(f"format {manifest.get('format')} {manifest.get('version')}: expected "
                   f"{FORMAT} {VERSION}")
        return why
    for key in ("units", "buffers", "calls", "loop", "records", "table", "hashes"):
        if key not in manifest:
            why.append(f"missing {key}")
    if why:
        return why
    names = {b["name"] for b in manifest["buffers"]}
    for b in manifest["buffers"]:
        a = arrays.get(f"buffer.{b['name']}")
        if a is None or a.dtype != np.uint8 or a.size != int(b["bytes"]):
            why.append(f"buffer {b['name']}: {b['bytes']} bytes in the manifest, the arrays "
                       f"hold {None if a is None else a.size}")
    for k, c in enumerate(manifest["calls"]):
        for e in [*c["operands"], c["out"]]:
            if e is not None and e[0] not in names:
                why.append(f"call {k}: buffer {e[0]} is not listed")
        if c["unit"] not in manifest["units"]:
            why.append(f"call {k}: unit {c['unit']} is not in the kernel's units")
    for k, w in enumerate(manifest["records"]):
        if len(w) != seq.REC_WORDS:
            why.append(f"record {k}: {len(w)} words")
    return why


def write(stem: str | Path, program: Any, sources: list[dict[str, Any]] | None = None
          ) -> tuple[Path, Path]:
    """Write a compiled program (``runtime.program.Program``) and its golden run.
    ``sources``: per recorded call, where its frames came from (manifest ``source``)."""
    from agentsparse.harness.operator.model import seq

    comp = program.compiled
    if comp is None:
        raise BridgeError("compile the program before writing it")
    bufs = program.buffers()
    name_of = {b.address: f"b{k}" for k, b in enumerate(bufs)}
    gold = program.golden()
    arrays: dict[str, np.ndarray] = {}
    for b in bufs:
        b.sync_from_device(b.nbytes)
        arrays[f"buffer.{name_of[b.address]}"] = np.array(b.host[:b.nbytes], dtype=np.uint8)
    for k, region in enumerate(gold["regions"]):
        arrays[f"expected.{k}"] = np.frombuffer(region, dtype=np.uint8).copy()

    def ref(buf: Any, n: int) -> list[Any] | None:
        return None if buf is None else [name_of[buf.address], int(n)]

    calls = []
    for k, rc in enumerate(program.calls):
        p = rc.plan
        calls.append({"unit": p.unit.name, "frames": p.frames, "frame_bytes": p.frame_bytes,
                      "cfg_user": p.cfg_user, "operands": [ref(b, n) for b, n in p.entries],
                      "out": ref(p.out, p.out_capacity),
                      "engine_tables": None if p.engine_tables is None else
                      [[ref(b, n) for b, n in t] for t in p.engine_tables],
                      "bind": dict(comp.records[comp.call_records[k]].bind),
                      "expected": p.frames * p.out_frame_bytes,
                      "source": (sources or [{}] * len(program.calls))[k]})
    from agentsparse.harness.operator import units as op_units

    regs = {}
    for rc in program.calls:
        u = rc.plan.unit
        if u.root is not None:
            regs[u.name] = op_units.registration(u)
    manifest = {"format": FORMAT, "version": VERSION, "units": comp.units,
                "study_units": regs, "n_eng": comp.n_eng,
                "buffers": [{"name": name_of[b.address], "address": b.address,
                             "channel": b.channel, "bytes": b.nbytes} for b in bufs],
                "calls": calls,
                "loop": {"n_tokens": comp.n_tokens, "entry": comp.entry_pc,
                         "v_init": comp.v_init, "v_stride": comp.v_stride},
                "records": [seq.encode(r) for r in comp.records],
                "table": [list(e) for e in comp.table],
                "hashes": gold["hashes"], "hash_acc": gold["hash_acc"]}
    why = validate(manifest, arrays)
    if why:
        raise BridgeError("program capture invalid: " + "; ".join(why))
    mpath, apath = paths(stem)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    np.savez(apath, **arrays)
    return mpath, apath


def read(stem: str | Path) -> OperatorProgram:
    mpath, apath = paths(stem)
    if not mpath.is_file() or not apath.is_file():
        raise BridgeError(f"no program capture at {mpath} / {apath}")
    manifest = json.loads(mpath.read_text())
    with np.load(apath) as z:
        arrays = {k: z[k] for k in z.files}
    why = validate(manifest, arrays)
    if why:
        raise BridgeError(f"{mpath}: " + "; ".join(why))
    return OperatorProgram(manifest, arrays, mpath)
