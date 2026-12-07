"""Reading the bench's report lines (bench.py) into one run's record, and the text report
of a whole check (``stall.txt``, what the command prints).

Cycle numbers are absolute, the same as ``asp trace`` prints for the run's VCD (bench.py);
``cycles`` is the length of the call, from ``ap_start`` to ``ap_done``.

Per stream, ``waits`` says what it was waiting on when the run ended: ``ready`` (an input
the bench offered that the task did not take: the task is not reading it), ``valid`` (an
output word owed that the task did not write), ``gap`` (the bench was inserting a stall:
seen only with a watchdog shorter than a stall burst), ``bench`` (an output the task
offered while the bench held ready low), ``producer`` (an input of a producer,
``--producer``, whose writer is blocked on another of its streams), or ``-`` (nothing
owed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .bench import GAP_CYCLES as GAP
from .bench import TB
from .ports import StallError

VERDICTS = {
    "pass": "PASS",
    "deadlock": "DEADLOCK",
    "missing": "MISSING WORDS",
    "mismatch": "MISMATCH",
    "unconsumed": "INPUT LEFT",
    "crossed": "CALLS CROSSED",
    "timeout": "TIMEOUT",
}
WAITS = {"ready": "ready: the task does not read it",
         "valid": "valid: the task does not write it",
         "gap": "gap: the bench was stalling it",
         "bench": "ready: the bench held it back",
         "producer": "producer: its writer is blocked on another stream",
         "-": "-"}


def _int(s: str) -> int:
    return int(s)


def _hex(s: str) -> int | None:
    try:
        return int(s, 16)
    except ValueError:  # x or z bits
        return None


def parse(path: Path) -> dict[str, Any]:
    """One run's result from the bench's report file."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as exc:
        raise StallError(f"the bench wrote no report ({path}): {exc}") from exc
    run: dict[str, Any] = {"streams": {}, "fifos": []}
    for line in lines:
        f = line.split()
        if not f:
            continue
        key = f[0]
        if key == "verdict":
            run["verdict"] = f[1]
        elif key in ("cycle", "start", "done", "quiet", "thr", "seed", "calls_done"):
            run[key] = _int(f[1])
        elif key == "gate":
            k, fin, fout, open_ = map(_int, f[3:7])
            run.setdefault("gates", []).append({"in": f[1], "out": f[2], "k": k,
                                                "in_frames": fin, "out_frames": fout,
                                                "open": bool(open_)})
        elif key == "producer":
            g, n, total, who = map(_int, f[1:5])
            run.setdefault("producers", []).append(
                {"group": g, "words": n, "total": total, "next": None if who >= 255 else who})
        elif key == "pchan":  # words a channel producer put on each of its streams
            g, j, w = map(_int, f[1:4])
            for p in run.get("producers") or []:
                if p["group"] == g:
                    p.setdefault("put", {})[j] = w
        elif key == "crossed":
            call, stream, n = map(_int, f[1:4])
            if call >= 0:
                run["crossed"] = {"call": call, "stream_index": stream, "words": n}
        elif key == "in":
            n, total, last, v, off, stalls = map(_int, f[2:8])
            waits = "-" if n >= total else "ready" if (v or off) else "gap"
            run["streams"][f[1]] = {"dir": "in", "beats": n, "total": total,
                                    "last_handshake": last, "waits": waits,
                                    "stall_cycles": stalls}
        elif key == "out":
            n, total, last, valid, dv, extra, bad_n, bad = map(_int, f[2:10])
            waits = "-" if n >= total else "bench" if (valid or dv) else "valid"
            s = {"dir": "out", "beats": n, "total": total, "last_handshake": last,
                 "waits": waits, "extra": extra, "mismatches": bad_n,
                 "stall_cycles": _int(f[12])}
            if bad >= 0:
                s["first_mismatch"] = {"index": bad, "got": _hex(f[10]),
                                       "want": _hex(f[11])}
            run["streams"][f[1]] = s
        elif key == "fifo":
            full_n, empty_n, count = map(_int, f[2:5])
            run["fifos"].append({"path": f[1], "full": not full_n, "empty": not empty_n,
                                 "count": None if count < 0 else count})
    if "verdict" not in run:
        raise StallError(f"the bench's report {path} has no verdict line")
    start, done = run.get("start", -1), run.get("done", -1)
    if done >= 0:
        run["cycles"] = done - start
    elif run["verdict"] == "pass":  # ap_ctrl_none: to the last output word
        lasts = [s["last_handshake"] for s in run["streams"].values()
                 if s["dir"] == "out" and s["last_handshake"] >= 0]
        run["cycles"] = max(lasts) - start if lasts else None
    else:
        run["cycles"] = None
    return run


def hang_hint(run: dict[str, Any], fifo_info: dict[str, dict[str, Any]]) -> str | None:
    """A line on the shallow-FIFO pattern: a data FIFO full beside one empty."""
    data = [f for f in run["fifos"] if not fifo_info.get(f["path"], {}).get("start")
            and not fifo_info.get(f["path"], {}).get("scalar")]
    full = [f["path"] for f in data if f["full"]]
    empty = [f["path"] for f in data if f["empty"]]
    if run["verdict"] == "deadlock" and full and empty:
        return (f"FULL {', '.join(full)} beside EMPTY {', '.join(empty)}: a producer blocked "
                "on a full FIFO while its consumer waits on an empty one (C simulation, "
                "which runs processes one after another, cannot see this); deepen the full "
                "FIFO or interleave the producer's writes")
    return None


def producer_waits(r: dict[str, Any], producers: list[dict[str, Any]]) -> None:
    """A producer's stream with words left that is not its next one waits on the producer,
    not on a gap the bench drew: said so in ``waits``."""
    for p in r.get("producers") or []:
        if p["group"] >= len(producers):
            continue
        names = producers[p["group"]]["streams"]
        for j, name in enumerate(names):
            s = r["streams"].get(name)
            if s and s["waits"] == "gap" and p["next"] != j:
                s["waits"] = "producer"


def producer_lines(r: dict[str, Any], producers: list[dict[str, Any]]) -> list[str]:
    """Per producer of a failed run: which stream its next word is on and why it is not
    taken (the stream the producer is blocked on)."""
    out = []
    for p in r.get("producers") or []:
        if p["group"] >= len(producers):
            continue
        names = producers[p["group"]]["streams"]
        depth = int(producers[p["group"]].get("depth", 0))
        head = (f"producer ({', '.join(names)}; {channel_text(depth)}): {p['words']} of "
                f"{p['total']} words {'written' if depth else 'taken'}")
        if p["next"] is None or p["words"] >= p["total"]:
            out.append(f"{head}, finished")
            continue
        name = names[p["next"]] if p["next"] < len(names) else "?"
        s = r["streams"].get(name) or {}
        if depth:
            held = (p.get("put") or {}).get(p["next"], 0) - s.get("beats", 0)
            why = (f"its channel full, {held} of {depth} words: the task does not read it"
                   if held >= depth else f"its channel holds {held} of {depth}: the bench "
                   "was stalling the producer, or the call's words are not released yet")
            out.append(f"{head}; blocked writing {name} ({why}), so no word of the other "
                       "streams follows")
            continue
        why = {"ready": "offered, the task does not read it",
               "gap": "the bench was stalling it"}.get(s.get("waits", ""), "waiting")
        out.append(f"{head}; blocked on {name} (its word {s.get('beats', 0) + 1} of "
                   f"{s.get('total', '?')}: {why}), so no word of the other streams follows")
    return out


def channel_text(depth: int) -> str:
    """``channels 2 words deep`` (0: channels that hold no word)."""
    return (f"channels {depth} word{'s' if depth != 1 else ''} deep" if depth
            else "channels that hold no word")


def full_fifos(r: dict[str, Any], fifo_info: dict[str, dict[str, Any]]) -> list[str]:
    """The data FIFOs full when the run ended (start FIFOs and scalar copies left out),
    ``path (count of depth)``."""
    out = []
    for f in r.get("fifos") or []:
        info = fifo_info.get(f["path"], {})
        if f["full"] and not info.get("start") and not info.get("scalar"):
            depth = info.get("depth")
            occ = f" ({f['count']} of {depth})" if f["count"] is not None and depth else ""
            out.append(f"{f['path']}{occ}")
    return out


def headline(record: dict[str, Any]) -> str:
    """One line on the check: PASS with its cycles, or the first failed run, what it waits
    on, the producer it blocked and the full FIFOs (the note of the stall step's record)."""
    runs = record.get("runs") or []
    bad = next((r for r in runs if r["verdict"] != "pass"), None)
    if bad is None:
        cyc = [r["cycles"] for r in runs if r.get("cycles") is not None]
        return (f"PASS: {len(runs)} runs" + (f", {min(cyc)}..{max(cyc)} cycles" if cyc else ""))
    fifo_info = {f["path"]: f for f in record.get("fifos", [])}
    parts = [f"{VERDICTS.get(bad['verdict'], bad['verdict'])} at stall {bad['rate']:.2f} seed "
             f"{bad['seed']}"]
    waits = [f"{n} {s['beats']}/{s['total']} {WAITS[s['waits']].split(':')[0]}"
             for n, s in bad["streams"].items() if s["waits"] != "-"]
    if waits:
        parts.append("waiting: " + ", ".join(waits))
    mism = [f"{n} word {s['first_mismatch']['index']}" for n, s in bad["streams"].items()
            if s.get("first_mismatch")]
    if mism:
        parts.append("first mismatch: " + ", ".join(mism))
    parts += producer_lines(bad, record.get("producers") or [])
    full = full_fifos(bad, fifo_info)
    if full:
        empty = [f["path"] for f in bad.get("fifos") or [] if f["empty"]
                 and not fifo_info.get(f["path"], {}).get("start")
                 and not fifo_info.get(f["path"], {}).get("scalar")]
        parts.append("FULL FIFO " + ", ".join(full)
                     + (f" beside EMPTY {', '.join(empty)}" if empty else ""))
    return "; ".join(parts)


def _fmt_word(v: int | None) -> str:
    return "x" if v is None else f"0x{v:x}"


def run_text(r: dict[str, Any], fifo_info: dict[str, dict[str, Any]],
             watchdog: int, control: str = "ap_ctrl_hs",
             producers: list[dict[str, Any]] | None = None) -> list[str]:
    """One run's lines. Cycle numbers are the bench's (asp trace's on the run's VCD with
    ``--scope asp_stall_tb``)."""
    verdict = VERDICTS.get(r["verdict"], r["verdict"])
    head = f"run stall {r['rate']:.2f} seed {r['seed']}: {verdict}"
    start = r.get("start", 0)
    if r["verdict"] == "pass":
        head += f", {r['cycles']} cycles"
    elif r["verdict"] in ("deadlock", "missing"):
        done = (f"ap_done at cycle {r['done']}" if r["done"] >= 0 else "ap_done not seen"
                if control not in ("none", "detached") else "no block control: a task "
                "that ended short reads the same")
        head += (f" at cycle {r['cycle']}: no handshake for {watchdog} cycles (started at "
                 f"cycle {start}; {done})")
    elif r["verdict"] == "timeout":
        head += f" after {r['cycle'] - start} cycles, still active"
    out_x = []
    if r.get("crossed"):
        c = r["crossed"]
        names = list(r["streams"])
        n = names[c["stream_index"]] if 0 <= c["stream_index"] < len(names) else "?"
        out_x.append(f"  call {c['call'] + 1} ended (ap_done) with {c['words']} words moved on "
                     f"stream {n}, not {c['call'] + 1} calls' worth: a call read or wrote "
                     "words of another call (leftover state carries into the next call)")
    held = []
    for g in r.get("gates") or []:
        s_in = r["streams"].get(g["in"]) or {}
        if r["verdict"] != "pass" and not g["open"] and s_in.get("beats", 0) < s_in.get(
                "total", 0):
            held.append(f"  held: {g['in']} frame {g['in_frames'] + 1} waits for {g['out']} "
                        f"frame {g['in_frames'] + 1 - g['k']}; the task has written "
                        f"{g['out_frames']}")
    if held:
        out_x += held + [
            "  a held input means the task holds what it read until the next input comes (a "
            "stalled pipeline), or waits for an answer before sending its request (a read "
            "scheduled first), or the gate's frames or K do not match the task's protocol: "
            "the gate is an assumption (--frame NAME=BIT for frames of several words, :K for "
            "the inputs the system lets run ahead); asp lint --hls-build names a scheduling "
            "cause (docs/verification.md, 'Two HLS hangs only co-simulation shows')"]
    out = [head, *out_x]
    if r["verdict"] == "pass":
        return out
    out += [f"  {line}" for line in producer_lines(r, producers or [])]
    w = max([6] + [len(n) for n in r["streams"]])
    out.append(f"  {'stream':<{w}}  dir  {'beats':>9}  {'last hs':>7}  waits on")
    for n, s in r["streams"].items():
        last = "-" if s["last_handshake"] < 0 else str(s["last_handshake"])
        out.append(f"  {n:<{w}}  {s['dir']:<3}  {s['beats']:>4}/{s['total']:<4}  {last:>7}  "
                   f"{WAITS[s['waits']]}")
        if s.get("first_mismatch"):
            m = s["first_mismatch"]
            out.append(f"  {'':<{w}}  first mismatch at word {m['index']}: got "
                       f"{_fmt_word(m['got'])}, want {_fmt_word(m['want'])} "
                       f"({s['mismatches']} words differ)")
        if s.get("extra"):
            out.append(f"  {'':<{w}}  {s['extra']} words more than expected")
    if r["fifos"]:
        out.append("  internal FIFOs (state when the run ended):")
        fw = max(len(f["path"]) for f in r["fifos"])
        for f in r["fifos"]:
            info = fifo_info.get(f["path"], {})
            state = "FULL" if f["full"] else "EMPTY" if f["empty"] else "partly filled"
            depth = info.get("depth")
            occ = f" ({f['count']} of {depth})" if f["count"] is not None and depth else ""
            kind = (" scalar copy" if info.get("scalar") else
                    " start FIFO" if info.get("start") else "")
            out.append(f"  {f['path']:<{fw}}  depth {depth if depth else '?':<4} "
                       f"{state}{occ}  [{info.get('module', '')}]{kind}")
    hint = hang_hint(r, fifo_info)
    if hint:
        out.append(f"  hint: {hint}")
    if r["verdict"] == "deadlock":
        out.append(f"  if the task computes for more than {watchdog} cycles between "
                   "transfers, this is no hang: run again with a larger --watchdog")
    if r.get("vcd"):
        lasts = [s["last_handshake"] for s in r["streams"].values()]
        out.append(f"  trace: asp trace {r['vcd']} --scope {TB} --around "
                   f"{max(lasts + [start])}")
    return out


def text(record: dict[str, Any]) -> str:
    """The text report of a whole check."""
    fifo_info = {f["path"]: f for f in record.get("fifos", [])}
    verdict = "PASS" if record["ok"] else "FAIL"
    lines = [f"asp harness stall: {verdict} ({record['top']}; {len(record['runs'])} runs, "
             f"watchdog {record['watchdog']} cycles)"]
    if not record.get("fifos"):
        lines.append("  no internal FIFO found by name (if_full_n / if_empty_n)")
    from .run import gates_line

    lines.append("  gates: " + (gates_line(record["gates"]) if record.get("gates") else
                                "none (every input offered from the start)"))
    for w in record.get("gate_warnings") or []:
        lines.append(f"  warning: {w}")
    for p in record.get("producers") or []:
        how = p["order"] if p["order"] == "round robin" else f"the order of {p['order']}"
        depth = int(p.get("depth", 0))
        lines.append(f"  producer: {', '.join(p['streams'])} from one writer, {how}, "
                     f"{channel_text(depth)}: "
                     + ("a word is written when its stream's channel has room, as a blocking "
                        "write into a FIFO of that depth" if depth else
                        "a word is offered only after the one before it was taken, on any of "
                        "them (stricter than any real channel)"))
    sp = record.get("spec") or {}
    control = (sp.get("control") or {}).get("style", "none") if sp else "ap_ctrl_hs"
    if sp.get("unused_outputs"):
        lines.append(f"  outputs not checked: {', '.join(sp['unused_outputs'])}")
    held = [(p, v) for st in sp.get("streams", []) for p, v in (st.get("drive") or {}).items()
            if isinstance(v, int)] + list((sp.get("tie") or {}).items())
    if held:
        lines.append("  inputs held constant: " + ", ".join(f"{p} = {v}" for p, v in held))
    for st in record.get("streams", []):
        if st.get("note"):
            lines.append(f"  note: stream {st['name']}: {st['note']}")
    if record.get("calls", 1) > 1:
        how = ("ap_start again after each ap_done, every call's input there from the start"
               if control not in ("none", "detached") else
               f"each batch after the last was taken and a gap of up to {GAP} cycles")
        lines.append(f"  {record['calls']} calls back to back, no reset between: {how}")
    if sp and control in ("none", "detached"):
        what = "done to wait for (detached)" if control == "detached" else "block control"
        lines.append(f"  no {what}: each run ends {record['watchdog']} quiet cycles "
                     "after the last expected word; a word later than that is not seen")
    for r in record["runs"]:
        lines += run_text(r, fifo_info, record["watchdog"], control,
                          record.get("producers"))
    cyc = "; ".join(f"stall {r['rate']:.2f} seed {r['seed']}: "
                    + (str(r["cycles"]) if r["verdict"] == "pass" else
                       VERDICTS.get(r["verdict"], r["verdict"]))
                    for r in record["runs"])
    lines.append(f"cycles from ap_start to ap_done (or to the last output word): {cyc}")
    return "\n".join(lines) + "\n"
