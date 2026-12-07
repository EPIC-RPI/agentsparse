"""One stall check (``asp harness stall``): elaborate the sources, take or derive the
interface description, bind the stream files and scalars, generate the bench, compile it
once with Verilator and run it at stall rate 0 and at the given rate for each seed. The
record (``stall.json``) and the text report (``stall.txt``) go to the output directory,
with the bench, its build and each run's report lines.

Layout of ``out``: ``stall.json``, ``stall.txt``, ``spec.json`` (the description used),
``streams/<name>.hex`` (normalised stream files the bench reads), ``bench/`` (the
generated SystemVerilog, C++ main and Verilator's build), ``runs/<label>.txt`` (each
run's report lines; ``.vcd`` with ``vcd=True``).
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import re
import shutil
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

from . import bench, fifos, ports, report, spec, words
from .ports import StallError

FORMAT = "agentsparse-stall-run/1"
COMPILE_TIMEOUT_S = 1800
RUN_TIMEOUT_S = 1800
MAX_STALL = 0.95


def threshold(rate: float) -> int:
    """The bench's stall threshold (out of 65536) of a stall probability."""
    return round(rate * 65536)


STALL_CYCLES = ("input: the gap cycles the bench inserted before a word (it had a word and "
                "withheld it); output: the cycles its ready (full_n, TREADY) was low while a "
                "word was owed; 0 at stall 0")


def _side_note(s: dict[str, Any], ws: list[int], widths: dict[str, int] | None) -> str | None:
    """A note on a stream whose word has side channels (AXI-Stream) that no word sets."""
    if not widths or len(s["data"]) < 2 or not ws:
        return None
    low = widths.get(s["data"][-1])
    if low is None or any(w >> low for w in ws):
        return None
    return (f"no word sets a bit above {s['data'][-1]}: the word is "
            f"{{{', '.join(s['data'])}}}, most significant first, so "
            f"{', '.join(s['data'][:-1])} {'are driven' if s['dir'] == 'in' else 'are expected'}"
            " 0 in every word")


def bind(sp: dict[str, Any], stream_files: dict[str, Path], scalar_values: dict[str, int],
         out: Path, widths: dict[str, int] | None = None, calls: int = 1,
         bounds: dict[str, list[int]] | None = None,
         ) -> tuple[dict[str, int], dict[str, str], dict[str, int], list[dict]]:
    """Counts and normalised files per stream, values per scalar port, and the stream
    entries of the record (with a ``note`` where the file looks like it misses the side
    channels; ``widths``: the top's port widths). ``calls``: a stream given one file
    holds its words that many times (one call's each); given ``calls`` files, one per
    call. ``bounds``, when given, is filled with each stream's words through each
    call."""
    files: dict[str, list[Path]] = {}
    for name, path in stream_files.items():
        s = spec.stream_named(sp, name)
        if s is None:
            raise StallError(f"--stream {name}: no such stream; the task's streams: "
                             f"{', '.join(x['name'] for x in sp['streams'])}")
        paths = [Path(x) for x in path] if isinstance(path, list | tuple) else [Path(path)]
        if len(paths) not in (1, calls):
            raise StallError(f"--stream {name}: {len(paths)} files for {calls} calls (one "
                             "file is every call's words; else one file per call)")
        files[s["name"]] = paths
    missing = [s["name"] for s in sp["streams"] if s["name"] not in files]
    if missing:
        raise StallError("every stream needs its words (--stream NAME=FILE: an input's "
                         "words, an output's expected words from C simulation); missing: "
                         + ", ".join(missing))
    (out / "streams").mkdir(parents=True, exist_ok=True)
    counts, norm, entries = {}, {}, []
    bounds = {} if bounds is None else bounds
    for s in sp["streams"]:
        srcs = files[s["name"]]
        per_call = [words.read(f, s["width"], f"stream {s['name']}") for f in srcs]
        if len(per_call) == 1:
            per_call = per_call * calls
        ws = [w for c in per_call for w in c]
        bounds[s["name"]] = [sum(len(c) for c in per_call[:j + 1]) for j in range(calls)]
        src = srcs[0]
        dst = (out / "streams" / f"{s['name']}.hex").resolve()
        words.write(dst, ws, s["width"])
        if (s["dir"] == "out" and not ws
                and (sp.get("control") or {}).get("style", "none") in ("none", "detached")):
            raise StallError(
                f"stream {s['name']} has no expected words and the task has no block "
                "control (ap_ctrl_none): nothing would tell the end of the run but the "
                "watchdog, and a pass would only mean no word came out within it. Give "
                "the words C simulation produced")
        counts[s["name"]], norm[s["name"]] = len(ws), str(dst)
        entry = {"name": s["name"], "dir": s["dir"], "file": str(Path(src).resolve()),
                 "sha256": words.sha256(src), "words": len(per_call[0])}
        if len(srcs) > 1:
            entry["files"] = [{"file": str(f.resolve()), "sha256": words.sha256(f),
                               "words": len(c)} for f, c in zip(srcs, per_call, strict=True)]
        note = _side_note(s, ws, widths)
        if note:
            entry["note"] = note
        entries.append(entry)
    values: dict[str, int] = {}
    for name, v in scalar_values.items():
        sc = spec.scalar_named(sp, name)
        if sc is None:
            raise StallError(f"--scalar {name}: no such scalar; the task's scalars: "
                             f"{', '.join(x['name'] for x in sp.get('scalars', [])) or 'none'}")
        if v < 0 or v >> sc["width"]:
            raise StallError(f"--scalar {name}={v} does not fit {sc['width']} bits")
        values[sc["port"]] = v
    unset = [sc["name"] for sc in sp.get("scalars", []) if sc["port"] not in values]
    if unset:
        raise StallError(f"scalars without a value (--scalar NAME=VALUE): {', '.join(unset)}")
    return counts, norm, values, entries


def compile_bench(sv: str, srcs: list[Path], build: Path, *, trace: bool,
                  incdirs: list[Path] | None = None) -> Path:
    build.mkdir(parents=True, exist_ok=True)
    tb, main = build / f"{bench.TB}.sv", build / "main.cpp"
    tb.write_text(sv)
    main.write_text(bench.main_cpp(trace))
    obj = build / "obj"
    args = ["--cc", "--exe", "--build", "--build-jobs", "2", "-Wno-fatal", "-Wno-lint",
            "-Wno-style", "--no-timing", "--top-module", bench.TB, "--Mdir", str(obj),
            "-o", bench.TB, *(["--trace"] if trace else []), str(tb), str(main),
            *(f"-I{d}" for d in incdirs or []), *map(str, srcs)]
    p = launch.verilator(args, timeout=COMPILE_TIMEOUT_S, cwd=build, log=build / "build.log")
    if p.missing:
        raise FileNotFoundError(p.why())
    exe = obj / bench.TB
    if not p.ok or not exe.is_file():
        errs = [ln for ln in p.output.splitlines() if ln.startswith("%Error")][:8]
        raise StallError(f"the bench did not compile ({build / 'build.log'}): "
                         + ("\n".join(errs) or p.why()))
    return exe


# --gate auto: (input name suffix, output name suffix, k) of one prefix: a command's next
# frame after its done; a response, an ack, a memory's data only after its request
AUTO_GATES = (("cmd", "done", 1), ("rsp", "req", 0), ("resp", "req", 0), ("ack", "tok", 0),
              ("ack", "token", 0), ("read_data", "read_addr", 0))
# an input left ungated under auto whose name says it answers something
ANSWER_LIKE = re.compile(r"ack|rsp|resp|read_data|answer|reply|status")


def _gate_key(name: str) -> tuple[str, str, bool]:
    """``(base, index, decorated)`` of a stream name for --gate auto: a trailing ``_<n>`` is
    the index (``kv_ack_0`` -> ``kv_ack``, ``0``), then ``_s``, ``_in`` / ``_out`` are
    dropped (``cmd_in`` -> ``cmd``, decorated)."""
    m = re.fullmatch(r"(.*?)_(\d+)", name)
    base, idx = (m.group(1), m.group(2)) if m else (name, "")
    bare = re.sub(r"_(?:s|in|out|i|o)$", "", base)
    return bare, idx, bare != base


def _auto_pairs(dirs: dict[str, str]) -> list[dict[str, Any]]:
    """Each input's pair by name (:data:`AUTO_GATES`, an index ``_<n>`` matching, a plural
    and ``_in``/``_out`` allowed); of several, the one named in the same style."""
    out = []
    for i in (n for n in dirs if dirs[n] == "in"):
        bi, ii, di = _gate_key(i)
        cands = []
        for o in (n for n in dirs if dirs[n] == "out"):
            bo, io, do = _gate_key(o)
            if ii != io:
                continue
            for (si, so, k), pi, po in itertools.product(AUTO_GATES, (False, True),
                                                         (False, True)):
                ni, no = si + "s" * pi, so + "s" * po
                if bi.endswith(ni) and bo.endswith(no) and bi[:-len(ni)] == bo[:-len(no)]:
                    cands.append(((pi != po) + (di != do), o, k))
                    break
        if cands:
            best = min(c[0] for c in cands)
            out += [{"in": i, "out": o, "k": k, "how": "auto"}
                    for score, o, k in cands if score == best]
    return out


def parse_gates(sp: dict[str, Any], gates: list[str], frames: dict[str, int]
                ) -> tuple[list[dict[str, Any]], list[str]]:
    """``IN:OUT[:K]`` gates (``auto``: the pairs :func:`_auto_pairs` finds by name; an
    explicit gate on the same pair replaces auto's), with ``frames`` (stream -> its last
    bit; a stream not named has a word a frame). Also the warnings: under auto, the inputs
    left ungated whose names look like answers."""
    dirs = {st["name"]: st["dir"] for st in sp["streams"]}
    widths = {st["name"]: st["width"] for st in sp["streams"]}
    if frames and not gates:
        raise StallError("--frame without --gate: frames only matter to a gate (give "
                         "--gate IN:OUT[:K] or --gate auto)")
    for name, bit in frames.items():
        if name not in dirs:
            raise StallError(f"--frame {name}: no such stream ({', '.join(dirs)})")
        if not 0 <= bit < widths[name]:
            raise StallError(f"--frame {name}={bit}: not a bit of its {widths[name]}-bit word")
    explicit: list[dict[str, Any]] = []
    auto = "auto" in gates
    for g in gates:
        if g == "auto":
            continue
        parts = g.split(":")
        if len(parts) not in (2, 3):
            raise StallError(f"--gate {g!r}: IN:OUT[:K] or auto")
        i, o = parts[0], parts[1]
        if dirs.get(i) != "in" or dirs.get(o) != "out":
            raise StallError(f"--gate {g}: {i} must be an input stream and {o} an output "
                             f"(inputs {[n for n in dirs if dirs[n] == 'in']}, outputs "
                             f"{[n for n in dirs if dirs[n] == 'out']})")
        try:
            k = int(parts[2]) if len(parts) == 3 else 1
        except ValueError:
            raise StallError(f"--gate {g}: K is a number of frames") from None
        if k < 0:
            raise StallError(f"--gate {g}: K must be 0 or more")
        if any((e["in"], e["out"]) == (i, o) for e in explicit):
            raise StallError(f"--gate {g}: {i}:{o} is gated twice")
        explicit.append({"in": i, "out": o, "k": k, "how": "given"})
    pairs = {(e["in"], e["out"]) for e in explicit}
    out = [a for a in (_auto_pairs(dirs) if auto else []) if (a["in"], a["out"]) not in pairs]
    out += explicit
    for g in out:
        g["in_last"], g["out_last"] = frames.get(g["in"]), frames.get(g["out"])
    if auto and not out:
        raise StallError("--gate auto: no pair of the task's streams by name (cmd/done, "
                         "rsp/req, ack/tok, read_data/read_addr, with an index _<n>): give "
                         "--gate IN:OUT[:K]")
    warn = []
    if auto:
        gated = {g["in"] for g in out}
        for n in dirs:
            if dirs[n] == "in" and n not in gated and ANSWER_LIKE.search(n):
                warn.append(f"--gate auto left input {n} ungated (its name looks like an "
                            "answer, no output pairs with it by name): it is offered from the "
                            f"start; give --gate {n}:<request>:0")
    return out, warn


def gates_line(gates: list[dict[str, Any]]) -> str:
    """``cmd->done k1; kv_ack_0->kv_tok_0[256] k0 (auto)``: the gates a run applied."""
    def side(n: str, bit: int | None) -> str:
        return n + (f"[{bit}]" if bit is not None else "")
    return "; ".join(f"{side(g['in'], g.get('in_last'))}->{side(g['out'], g.get('out_last'))} "
                     f"k{g['k']}" + (" (auto)" if g.get("how") == "auto" else "")
                     for g in gates)


ROUND_ROBIN = "round robin"
# words a producer's channel holds per stream: Vitis HLS's default stream depth; 0 is a
# channel that holds none (the next word offered only after the last was taken)
PRODUCER_DEPTH = 2
MAX_PRODUCER_STREAMS = 254  # the bench's order words are 8 bits (255: none left)


def parse_producer(text: str) -> tuple[list[str], Path | None, int]:
    """``A,B[:ORDER][@DEPTH]`` (``--producer``): the streams, the order file or None
    (round robin), and the depth of each stream's channel (default
    :data:`PRODUCER_DEPTH`)."""
    body, at, depth_text = text.rpartition("@")
    if not at:
        body, depth_text = text, ""
    names, sep, order = body.partition(":")
    streams = [n.strip() for n in names.split(",") if n.strip()]
    if len(streams) < 2 or (sep and not order) or (at and not depth_text.isdigit()):
        raise StallError(f"--producer {text!r}: A,B[,C...][:ORDER][@DEPTH] (two or more "
                         "input streams; ORDER a file of stream names, one a word; DEPTH "
                         f"the words each stream's channel holds, default {PRODUCER_DEPTH})")
    return streams, Path(order) if order else None, (int(depth_text) if at
                                                     else PRODUCER_DEPTH)


def _round_robin(per_call: list[list[int]]) -> list[int]:
    """Member positions in turn, a member skipped once its words of the call are out;
    call by call, so a call never takes a word of the next."""
    seq: list[int] = []
    for counts in per_call:
        left = list(counts)
        while any(left):
            for j, n in enumerate(left):
                if n:
                    seq.append(j)
                    left[j] -= 1
    return seq


def producers_for(sp: dict[str, Any], given: list[tuple[Any, ...]],
                  bounds: dict[str, list[int]], calls: int, out: Path
                  ) -> list[dict[str, Any]]:
    """The producers of the bench (bench.generate's ``producers``) and of the record: each
    given ``(streams, order file or None[, depth])`` checked (input streams, two or more,
    none in two producers; an order naming each stream as many times as it has words, one
    call's order (repeated) or every call's, each call's words within that call) and its
    order written to ``out/streams``."""
    idx = {s["name"]: k for k, s in enumerate(sp["streams"])}
    seen: set[str] = set()
    out_list = []
    for g, item in enumerate(given):
        names, order = item[0], item[1]
        depth = int(item[2]) if len(item) > 2 else PRODUCER_DEPTH
        if depth < 0:
            raise StallError(f"--producer {','.join(names)}: depth {depth} (0 or more)")
        members = []
        for n in names:
            s = spec.stream_named(sp, n)
            if s is None or s["dir"] != "in":
                raise StallError(f"--producer {','.join(names)}: {n} is not an input stream "
                                 "(inputs: " + ", ".join(x["name"] for x in sp["streams"]
                                                          if x["dir"] == "in") + ")")
            if s["name"] in seen:
                raise StallError(f"--producer: stream {s['name']} is in two producers")
            seen.add(s["name"])
            members.append(s["name"])
        if not 2 <= len(members) <= MAX_PRODUCER_STREAMS:
            raise StallError(f"--producer {','.join(names)}: two to "
                             f"{MAX_PRODUCER_STREAMS} streams")
        members.sort(key=idx.__getitem__)
        per_call = [[bounds[m][j] - (bounds[m][j - 1] if j else 0) for m in members]
                    for j in range(calls)]
        if order is None:
            seq, how = _round_robin(per_call), ROUND_ROBIN
        else:
            try:
                names_in = [ln.strip() for ln in Path(order).read_text().splitlines()
                            if ln.strip() and not ln.strip().startswith("#")]
            except OSError as exc:
                raise StallError(f"--producer order {order}: {exc}") from exc
            pos = {m: j for j, m in enumerate(members)}
            seq = []
            for n, name in enumerate(names_in, 1):
                s = spec.stream_named(sp, name)
                if s is None or s["name"] not in pos:
                    raise StallError(f"--producer order {order}:{n}: {name} is not one of "
                                     f"the producer's streams ({', '.join(members)})")
                seq.append(pos[s["name"]])
            totals = [sum(c[j] for c in per_call) for j in range(len(members))]
            one = [seq.count(j) for j in range(len(members))]
            if calls > 1 and all(c == per_call[0] for c in per_call) and one == per_call[0]:
                seq = seq * calls  # one call's order, every call
            elif one != totals:
                raise StallError(
                    f"--producer order {order}: names each stream "
                    + ", ".join(f"{m} {c}" for m, c in zip(members, one, strict=True))
                    + " times; its words are "
                    + ", ".join(f"{m} {c}" for m, c in zip(members, totals, strict=True))
                    + (f" over {calls} calls (or one call's, repeated)" if calls > 1 else ""))
            _per_call_order(seq, per_call, members, order)
            how = str(Path(order).resolve())
        (out / "streams").mkdir(parents=True, exist_ok=True)
        path = (out / "streams" / f"producer_{g}.hex").resolve()
        path.write_text("".join(f"{j:x}\n" for j in seq))
        out_list.append({"streams": members, "members": [idx[m] for m in members],
                         "order": how, "file": str(path), "total": len(seq),
                         "depth": depth})
    return out_list


def _per_call_order(seq: list[int], per_call: list[list[int]], members: list[str],
                    order: Path) -> None:
    """Each call's stretch of the order names exactly that call's words of each stream:
    the bench releases a call's words only with the call, so an order that reaches into
    the next call would stall the producer, a fault of the order read as the design's
    (since 2026-11-29)."""
    at = 0
    for j, counts in enumerate(per_call):
        part = seq[at:at + sum(counts)]
        got = [part.count(i) for i in range(len(members))]
        if got != counts:
            raise StallError(
                f"--producer order {order}: words {at + 1}..{at + sum(counts)} are call "
                f"{j + 1}'s and name " + ", ".join(
                    f"{m} {c}" for m, c in zip(members, got, strict=True))
                + "; that call has " + ", ".join(
                    f"{m} {c}" for m, c in zip(members, counts, strict=True))
                + " (an order may not take a word of the next call early)")
        at += sum(counts)


def copy_roms(srcs: list[Path], run_dir: Path) -> list[Path]:
    """The ``.dat`` files beside the RTL (Vitis HLS's ROM contents, read by
    ``$readmemh("<name>.dat")`` relative to the simulator's working directory) copied into
    ``run_dir``, each overwriting any earlier copy, and any other ``.dat`` there removed;
    returns their sources. Without them a ROM
    reads X (2026-11-28: a fused task's stall check failed on it). The same name in two
    source directories is refused: the simulator would read one of them (2026-11-28, a
    review: a reused run directory kept a stale ROM, and the first of two names won)."""
    found: dict[str, Path] = {}
    for d in sorted({Path(f).parent for f in srcs}):
        for f in sorted(d.glob("*.dat")):
            if f.name in found and found[f.name].resolve() != f.resolve():
                raise StallError(f"two ROM files named {f.name} beside the RTL ({found[f.name]} "
                                 f"and {f}): $readmemh reads it by name from one directory; "
                                 "rename one, or pass one source directory")
            found[f.name] = f
    # a .dat an earlier check left in a reused run directory, which this check does not
    # supply, would stand in for a missing ROM (2026-11-28): removed
    for old in run_dir.glob("*.dat"):
        if old.name not in found:
            old.unlink()
    for name, f in sorted(found.items()):
        shutil.copyfile(f, run_dir / name)
    return [found[n] for n in sorted(found)]


def check(rtl: list[str | Path], top: str, *, stream_files: dict[str, Path],
          scalar_values: dict[str, int], out: Path, spec_path: Path | None = None,
          stall: float = 0.3, seeds: list[int] | None = None, watchdog: int = 2000,
          max_cycles: int = 1_000_000, vcd: bool = False,
          detached: bool = False, calls: int = 1,
          incdirs: list[str | Path] | None = None,
          gates: list[str] | None = None, frames: dict[str, int] | None = None,
          producers: list[tuple[Any, ...]] | None = None
          ) -> dict[str, Any]:
    """Run the check; the record (also written to ``out/stall.json``). ``detached``: the
    task is driven as TAPA drives a detached one (``spec.detached``). ``calls``: the given
    words are one call's, and the task runs that many calls back to back without a reset
    (``bench.generate``). ``producers``: ``(streams, order file or None[, depth])`` each,
    input streams one producer writes in that order (round robin without a file) into
    channels ``depth`` words deep (default :data:`PRODUCER_DEPTH`)."""
    if calls < 1:
        raise StallError("--calls must be at least 1")
    if not 0.0 <= stall <= MAX_STALL:
        raise StallError(f"--stall {stall}: a probability from 0 to {MAX_STALL}")
    if watchdog < 1 or max_cycles < 1:
        raise StallError("--watchdog and --max-cycles must be positive")
    seeds = list(seeds or [1])
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    srcs = ports.sources(list(rtl))
    incs = [*ports.include_dirs(list(rtl)), *(Path(d).resolve() for d in incdirs or [])]
    design = ports.elaborate(srcs, top, stop=fifos.is_fifo, incdirs=incs)
    sp = spec.load(spec_path) if spec_path else spec.derive(design)
    if detached:
        sp = spec.detached(sp)
    spec.check(sp, design)
    (out / "spec.json").write_text(json.dumps(sp, indent=1) + "\n")
    widths = {p.name: p.width for p in design.ports}
    bounds: dict[str, list[int]] = {}
    counts, files, values, entries = bind(sp, stream_files, scalar_values, out, widths,
                                          calls=calls, bounds=bounds)
    found = fifos.find(design)
    gate_list, gate_warn = parse_gates(sp, gates or [], frames or {})
    prods = producers_for(sp, list(producers or []), bounds, calls, out)
    sv = bench.generate(sp, widths, counts, files, values, found, calls=calls,
                        bounds=bounds, gates=gate_list, producers=prods)
    exe = compile_bench(sv, srcs, out / "bench", trace=vcd, incdirs=incs)
    plan = [(0.0, seeds[0])] + ([(stall, s) for s in seeds] if stall > 0 else [])
    runs_dir = out / "runs"
    runs_dir.mkdir(exist_ok=True)
    roms = copy_roms(srcs, runs_dir)
    runs = []
    for rate, seed in plan:
        label = f"stall{rate:.2f}_seed{seed}"
        rep = runs_dir / f"{label}.txt"
        rep.unlink(missing_ok=True)
        args = [f"+thr={threshold(rate)}", f"+seed={seed}", f"+watchdog={watchdog}",
                f"+maxcyc={max_cycles}", f"+report={rep}"]
        if vcd:
            args.append(f"+vcd={runs_dir / f'{label}.vcd'}")
        p = launch.program(exe, args, timeout=RUN_TIMEOUT_S, cwd=runs_dir)
        if not p.ok:
            raise StallError(f"the bench did not run to its end ({label}): {p.why()}\n"
                             f"{p.tail(8)}")
        r = report.parse(rep)
        r.update({"rate": rate, "seed": seed, "label": label})
        report.producer_waits(r, prods)
        if vcd:
            r["vcd"] = str(runs_dir / f"{label}.vcd")
        runs.append(r)
    record = {
        "format": FORMAT,
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "top": top,
        "sources": [{"path": str(s), "sha256": words.sha256(s)} for s in [*srcs, *roms]],
        "spec": sp, "spec_derived": spec_path is None,
        "streams": entries, "scalars": values,
        "fifos": [f.to_json() for f in found],
        "tools": {"verilator": launch.version("verilator"), "bench": bench.VERSION},
        "stall": stall, "seeds": seeds, "watchdog": watchdog, "max_cycles": max_cycles,
        "calls": calls, "gates": gate_list, "gate_warnings": gate_warn,
        "producers": [{"streams": p["streams"], "order": p["order"], "words": p["total"],
                       "depth": p["depth"]} for p in prods],
        "roms": [r.name for r in roms],
        "runs": runs,
        "meanings": {"stall_cycles": STALL_CYCLES,
                     "cycles": "from ap_start to ap_done, or to the last output word "
                     "under ap_ctrl_none",
                     "last_handshake": "the cycle number asp trace prints for the run's "
                     "VCD (--scope asp_stall_tb)"},
        "ok": all(r["verdict"] == "pass" for r in runs),
    }
    (out / "stall.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "stall.txt").write_text(report.text(record))
    return record
