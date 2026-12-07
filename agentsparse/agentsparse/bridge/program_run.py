"""Records of sequencer program runs (contract results.md, "Program runs"): one record per
run of a program of calls by the on-card call sequencer (``runtime/program.py``,
``Program.run_card`` / ``run_fastsim``), through the package's record writer.

A run leaves a **run document** (JSON; a script's output, ``asp seq record`` reads it):

=======================  ============================================================
``backend``              ``card``, ``fastsim`` or ``sim`` (absent: ``card`` when it
                         names an ``xclbin``)
``xclbin``               the bitstream (card)
``clk_mhz``              the kernel clock the cycles are counted at
``units``                the kernel's units in UNIT_SEL order (else ``build.json``'s
                         beside the xclbin)
``program``              ``{"listing", "loop"}`` (``seq.disassemble``, ``seq.loop_line``)
                         or ``{"sha256"}``; else a ``program.txt`` listing beside the
                         document (a program without LOOP: one token)
``calls``                the calls the program makes
``seq``                  the sequencer-driven run: ``status`` (STATUS decoded),
                         ``calls`` (CALLS), ``cycles`` (CYCLES: START to the halt),
                         ``wall_s`` (host time from the first program write to the halt
                         seen), ``trace`` (parsed entries, oldest first; or top level),
                         ``trace_first``, ``bit_exact`` / ``n_exact`` (each call's output
                         against its expected bytes), ``hashes_equal_golden_walk``
``hashes_equal_host``    the trace's hashes against the host-driven run's, call by call
``host``                 the same calls host-driven: ``wall_s``, ``per_call_us``,
                         ``bit_exact``
``identity``             the card identity read while the run held the card
                         (``results.card_identity``); absent: read at record time
``started``              when the run started (ISO time), for the identity's check
``workload``, ``unit``   optional; else the document's stem and the called unit(s)
=======================  ============================================================

The record (:func:`build`): ``link: function`` when outputs were compared (else
``behaviour``), tier ``fpga`` on the card and ``sim_rtl`` in simulation (``params.memory``
names the preset), ``params.clk_mhz``. Metrics: ``calls``, ``calls_planned``,
``program_cycles`` and ``program_us`` (START to the halt), per call ``call_cycles_*`` (START
answered to done seen) and ``gap_cycles_*`` (one call seen done to the next START
answered: what the sequencer adds between calls) as ``min``, ``median``, ``mean`` and
``max`` with ``gap_us_median``, ``trace_entries``, ``hashes_checked``, ``hashes_equal``
(the trace's per-call configuration hashes against the golden walk) and
``hashes_equal_host``, ``outputs_checked`` / ``outputs_equal`` / ``bit_exact``,
``halt_code``, ``wall_us`` (host-timed span, not a speed claim: AGENTS.md rule 7) and, when
the same calls ran host-driven, ``host_wall_us`` and ``host_per_call_us``. ``ok``: the
program halted normally, and every check made held. ``tools``: ``program_run = "1"`` (the
maker's marker), ``program_sha256`` (``seq.digest``), ``program_records``,
``program_tokens``, ``halt`` (the halt code's name), ``trace_first``, ``identity_read``
(``run`` or ``record``) and, on the card, the identity every card-run record carries
(bridge.md, "What ran on the card"). The dossier lists these records in a table of their
own and in no other table, answer or check.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .errors import BridgeError

MARK = "program_run"  #: ``tools`` key on every record this module makes
BACKEND_TIER = {"card": "fpga", "fastsim": "sim_rtl", "sim": "sim_rtl"}
LISTING = "program.txt"  #: the listing a run writes beside its document


def is_program_run(rec: dict[str, Any]) -> bool:
    """A record of a sequencer program run (this module's marker)."""
    return str((rec.get("tools") or {}).get(MARK, "")) == "1"


def _stats(values: list[int], name: str, unit: str) -> dict[str, Any]:
    if not values:
        return {}
    return {f"{name}_min": (min(values), unit), f"{name}_median": (
        int(statistics.median_low(values)), unit),
        f"{name}_mean": (round(statistics.fmean(values), 2), unit),
        f"{name}_max": (max(values), unit)}


def trace_of(doc: dict[str, Any]) -> list[dict[str, int]]:
    """The run's trace entries, oldest first (parsed, or raw words as fastsim reads them)."""
    from agentsparse.harness.operator.model import seq as S

    tr = doc.get("trace")
    if tr is None:
        tr = (doc.get("seq") or {}).get("trace")
    if not tr:
        return []
    if isinstance(tr[0], dict):
        return [{k: int(e[k]) for k in ("call", "unit", "err", "t_start", "t_done", "hash")}
                for e in tr]
    return S.parse_trace([int(w) for w in tr])


def gaps(trace: list[dict[str, int]]) -> tuple[list[int], list[int]]:
    """``(call cycles, gaps)`` from a trace: each call's START answered to done seen, and
    each call's done seen to the next call's START answered."""
    calls = [e["t_done"] - e["t_start"] for e in trace]
    between = [trace[k]["t_start"] - trace[k - 1]["t_done"] for k in range(1, len(trace))]
    return calls, between


def program_identity(doc: dict[str, Any], path: Path | None) -> dict[str, Any]:
    """``{"sha256", "records", "tokens"}`` of the program that ran (module docstring,
    ``program``); raises ``BridgeError`` when neither the document nor a listing beside it
    says."""
    from agentsparse.harness.operator.model import seq as S

    prog = doc.get("program") or {}
    listing, loop = prog.get("listing"), prog.get("loop")
    if listing is None and path is not None and (path.parent / LISTING).is_file():
        listing = (path.parent / LISTING).read_text()
    if listing is None and not prog.get("sha256"):
        raise BridgeError("the run document names no program (a \"program\" entry with its "
                          f"listing, or {LISTING} beside it)")
    lines = [ln for ln in (listing or "").splitlines() if ln.strip()]
    tokens = 1
    if loop is None:
        if any(ln.split()[1:2] == ["LOOP"] for ln in lines):
            raise BridgeError("a program with LOOP needs its loop line (\"program\": "
                              "{\"loop\": seq.loop_line(...)})")
        loop = S.loop_line()
    else:
        tokens = int(str(loop).split()[2]) if str(loop).startswith("loop n_tokens") else 1
    sha = prog.get("sha256") or S.digest(listing, loop)
    return {"sha256": str(sha), "records": len(lines) if lines else prog.get("records"),
            "tokens": tokens}


def _units(doc: dict[str, Any]) -> list[str]:
    if doc.get("units"):
        return [str(u) for u in doc["units"]]
    if doc.get("xclbin"):
        try:
            build = json.loads(Path(doc["xclbin"]).with_name("build.json").read_text())
            return [str(u) for u in build.get("units") or []]
        except (OSError, json.JSONDecodeError):
            pass
    return []


def _artifact(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return str(path)


def build(root: Path | None, doc: dict[str, Any], *, path: Path | None = None,
          workload: str | None = None, unit: str | None = None,
          loaded: dict[str, Any] | None = None) -> dict[str, Any]:
    """The record of one program run (module docstring), validated, not yet written.
    ``root``: the study it goes into; ``path``: the run document (for its listing and the
    artifact); ``loaded``: what the card held, when called while the run holds the card
    (``card_identity.loaded_on_card``)."""
    from agentsparse.harness.operator.model import seq as S
    from agentsparse.results import records as rec_mod
    from agentsparse.results.card_identity import card_identity

    backend = str(doc.get("backend") or ("card" if doc.get("xclbin") else ""))
    if backend not in BACKEND_TIER:
        raise BridgeError(f"backend {backend!r}: one of {sorted(BACKEND_TIER)} (a card run "
                          "names its xclbin)")
    tier = BACKEND_TIER[backend]
    seq = doc.get("seq") or {}
    prog = program_identity(doc, path)
    trace = trace_of(doc)
    call_c, gap_c = gaps(trace)
    st = seq.get("status") or {}
    if isinstance(st, int):
        st = S.status_fields(st)
    code = int(st.get("code", -1)) if st else -1
    clk = float(doc.get("clk_mhz") or 0) or None
    units = _units(doc)
    called = sorted({units[e["unit"]] if e["unit"] < len(units) else f"unit{e['unit']}"
                     for e in trace})
    unit = unit or doc.get("unit") or ("+".join(called) if called else "program")
    m: dict[str, Any] = {}
    if seq.get("calls") is not None:
        m["calls"] = (int(seq["calls"]), "count")
    if doc.get("calls") is not None:
        m["calls_planned"] = (int(doc["calls"]), "count")
    if seq.get("cycles") is not None:
        m["program_cycles"] = (int(seq["cycles"]), "cycles")
        if clk:
            m["program_us"] = (round(int(seq["cycles"]) / clk, 3), "us")
    m.update(_stats(call_c, "call_cycles", "cycles"))
    m.update(_stats(gap_c, "gap_cycles", "cycles"))
    if gap_c and clk:
        m["gap_us_median"] = (round(statistics.median_low(gap_c) / clk, 4), "us")
    m["trace_entries"] = (len(trace), "count")
    checks: list[bool] = []
    if seq.get("hashes_equal_golden_walk") is not None:
        eq = bool(seq["hashes_equal_golden_walk"])
        m["hashes_checked"] = (sum(1 for e in trace if e["err"] == S.ERR_NONE), "count")
        m["hashes_equal"] = (eq, "bool")
        checks.append(eq)
    if doc.get("hashes_equal_host") is not None:
        m["hashes_equal_host"] = (bool(doc["hashes_equal_host"]), "bool")
        checks.append(bool(doc["hashes_equal_host"]))
    outputs = seq.get("bit_exact") is not None
    if outputs:
        n = int(doc.get("calls") or seq.get("calls") or 0)
        eq_n = int(seq["n_exact"]) if seq.get("n_exact") is not None else (
            n if seq["bit_exact"] else None)
        m["bit_exact"] = (bool(seq["bit_exact"]), "bool")
        if n:
            m["outputs_checked"] = (n, "count")
        if eq_n is not None:
            m["outputs_equal"] = (eq_n, "count")
        checks.append(bool(seq["bit_exact"]))
    m["halt_code"] = (code, "count")
    if seq.get("wall_s") is not None:
        m["wall_us"] = (round(float(seq["wall_s"]) * 1e6, 1), "us")
    host = doc.get("host") or {}
    if host.get("wall_s") is not None:
        m["host_wall_us"] = (round(float(host["wall_s"]) * 1e6, 1), "us")
    if host.get("per_call_us") is not None:
        m["host_per_call_us"] = (round(float(host["per_call_us"]), 2), "us")
    halted = bool(st) and code == S.ERR_NONE and bool(st.get("done"))
    ok = halted and all(checks)
    tools: dict[str, str] = {
        MARK: "1", "backend": backend, "program_sha256": prog["sha256"],
        "program_records": str(prog["records"]), "program_tokens": str(prog["tokens"]),
        "halt": ("HALT" if code == S.ERR_NONE and st.get("done") else S.ERRORS.get(
            code, f"code {code}")) if code >= 0 else "not read",
        "trace_first": str(int(seq.get("trace_first") or 0)), "mode": "seq"}
    params: dict[str, Any] = {}
    note_id = ""
    if backend == "card":
        ident = doc.get("identity")
        if isinstance(ident, dict) and ident:
            tools.update({str(k): str(v) for k, v in ident.items()})
            tools["identity_read"] = "run"
        else:
            tools.update(card_identity(doc.get("xclbin"), started=doc.get("started"),
                                       loaded=loaded))
            tools["identity_read"] = "run" if loaded is not None else "record"
        if tools.get("clk_mhz"):
            params["clk_mhz"] = float(tools["clk_mhz"])
        if tools.get("identity_unverified"):
            note_id = f"IDENTITY UNVERIFIED ({tools['identity_unverified']}); "
    else:
        if doc.get("memory"):
            params["memory"] = str(doc["memory"])
            tools["memory"] = str(doc["memory"])
    if clk and "clk_mhz" not in params:
        params["clk_mhz"] = clk
    stem = path.name.removesuffix(".json") if path is not None else "program"
    workload = workload or doc.get("workload") or stem
    gap_txt = (f"gap from a call seen done to the next START {statistics.median_low(gap_c)} "
               f"cycles (median; min {min(gap_c)}, max {max(gap_c)})" if gap_c else
               "no gap (one call or no trace)")
    note = (f"{note_id}a sequencer program run on the {backend} backend: program "
            f"{prog['sha256'][:12]} ({prog['records']} records, {prog['tokens']} token(s)), "
            f"{seq.get('calls', '?')} of {doc.get('calls', '?')} calls, halt "
            f"{tools['halt']}; {seq.get('cycles', '?')} cycles START to halt; {gap_txt}; "
            f"per-call hashes {'equal' if all(checks) else 'NOT all equal'} where compared; "
            f"wall_us is the host's view of the whole program, not a speed claim")
    artifacts = [_artifact(path, root)] if path is not None else []
    kw: dict[str, Any] = {"unit": str(unit)}
    if root is None:
        kw |= {"study": "program", "visibility": "private", "harness": "operator"}
    return rec_mod.record(root, link="function" if outputs else "behaviour", tier=tier,
                          metrics=m, tools=tools, params=params, variant=doc.get("variant"),
                          role="candidate", estimated=False, ok=ok, workload=str(workload),
                          artifacts=artifacts, note=note, **kw)


def write(target: Path, doc: dict[str, Any], **kw: Any) -> tuple[dict[str, Any], Path]:
    """Build the record (:func:`build`, in the study at ``target``) and append it."""
    from agentsparse import study as _study
    from agentsparse.results import records as rec_mod

    try:
        root: Path | None = _study.find_root(Path(target))
    except _study.StudyError:
        root = None
    rec = build(root, doc, **kw)
    return rec, rec_mod.append(target, rec)


def document(prog: Any, run: dict[str, Any], *, backend: str, xclbin: str | None = None,
             units: list[str] | None = None, clk_mhz: float | None = None,
             **extra: Any) -> dict[str, Any]:
    """A run document (module docstring) from a compiled ``runtime.program.Program`` and
    the result of its ``run_card`` (or a fastsim program run): the program's listing and
    loop line, its calls, the sequencer's status, counters and trace."""
    from agentsparse.harness.operator.model import seq as S

    c = prog.compiled
    walk = prog.walk()
    status = run.get("status")
    if isinstance(status, int):
        status = S.status_fields(status)
    trace = run.get("trace") or []
    seq = {"status": status, "calls": run.get("calls"), "cycles": run.get("cycles"),
           "wall_s": run.get("wall_s"), "trace": trace,
           "trace_first": run.get("trace_first", 0),
           "hashes_equal_golden_walk": run.get("hashes_equal")}
    doc = {"format": "program-run", "version": "1.0", "backend": backend,
           "units": list(units or c.units), "clk_mhz": clk_mhz,
           "program": {"listing": prog.listing(),
                       "loop": S.loop_line(c.n_tokens, c.entry_pc, c.v_init, c.v_stride)},
           "calls": len(walk.calls), "seq": seq}
    if xclbin:
        doc["xclbin"] = str(xclbin)
    for k, v in extra.items():
        if k in ("bit_exact", "n_exact"):
            seq[k] = v
        else:
            doc[k] = v
    return doc


__all__ = ["BACKEND_TIER", "MARK", "build", "document", "gaps", "is_program_run",
           "program_identity", "trace_of", "write"]
