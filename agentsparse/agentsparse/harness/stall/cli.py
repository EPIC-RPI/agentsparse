"""``asp harness stall``: the subcommand (run.py does the work).

Exit codes (``agentsparse/exits.py``): 0 every run passed; 1 a run failed (deadlock,
mismatch, words missing, input left, timeout); 2 bad arguments or RTL the check cannot
take; 3 Verilator absent (nothing ran).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentsparse import exits

from .ports import StallError


def _pairs(items: list[str] | None, what: str) -> dict[str, str]:
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise StallError(f"{what} {item!r}: expected NAME=VALUE")
        out[name] = value
    return out


def _run(a: argparse.Namespace) -> int:
    from . import fifos, ports, report, run, spec

    try:
        if a.describe:
            design = ports.elaborate(ports.sources(a.rtl), a.top, stop=fifos.is_fifo,
                                     incdirs=[*ports.include_dirs(a.rtl),
                                              *(Path(d) for d in a.incdir or [])])
            sp = spec.load(Path(a.spec)) if a.spec else spec.derive(design)
            if a.detached:
                sp = spec.detached(sp)
            spec.check(sp, design)
            doc = {**sp, "fifos_found": [f.to_json() for f in fifos.find(design)]}
            print(json.dumps(doc, indent=1))
            return exits.OK
        if not a.out:
            raise StallError("--out DIR is required (the record, the bench and its runs)")
        scalars = {}
        for k, v in _pairs(a.scalar, "--scalar").items():
            try:
                scalars[k] = int(v, 0)
            except ValueError:
                raise StallError(f"--scalar {k}={v}: not an integer") from None
        streams: dict[str, list[Path]] = {}
        for item in a.stream or []:  # a name given again: the next call's file
            name, sep, value = item.partition("=")
            if not sep or not name or not value:
                raise StallError(f"--stream {item!r}: expected NAME=VALUE")
            streams.setdefault(name, []).append(Path(value))
        frames = {}
        for k, v in _pairs(a.frame, "--frame").items():
            try:
                frames[k] = int(v, 0)
            except ValueError:
                raise StallError(f"--frame {k}={v}: not a bit number") from None
        rec = run.check(a.rtl, a.top,
                        stream_files={k: v if len(v) > 1 else v[0]
                                      for k, v in streams.items()},
                        scalar_values=scalars, out=Path(a.out),
                        spec_path=Path(a.spec) if a.spec else None, stall=a.stall,
                        seeds=a.seed, watchdog=a.watchdog, max_cycles=a.max_cycles,
                        vcd=a.vcd, detached=a.detached,
                        calls=a.calls if a.calls is not None else 2 if a.detached else 1,
                        incdirs=a.incdir, gates=a.gate,
                        frames=frames,
                        producers=[run.parse_producer(x) for x in a.producer or []])
    except FileNotFoundError as exc:
        print(f"asp harness stall: SKIPPED: {exc}", file=sys.stderr)
        return exits.GAPS
    except StallError as exc:
        print(f"asp harness stall: {exc}", file=sys.stderr)
        return exits.USAGE
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        sys.stdout.write(report.text(rec))
        print(f"record: {Path(a.out) / 'stall.json'}")
    return exits.OK if rec["ok"] else exits.FAILED


def register(hsub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = hsub.add_parser(
        "stall", help="a generated dataflow task's RTL (Vitis HLS, TAPA) under seeded "
        "back-pressure: output words against C simulation's, a watchdog naming blocked "
        "streams and internal FIFO states (no study needed; tier sim_rtl, no record)")
    p.add_argument("rtl", nargs="+", metavar="RTL",
                   help="Verilog files or directories of .v/.sv (Vitis HLS syn/verilog, a "
                   "TAPA work directory's hdl/)")
    p.add_argument("--top", required=True, help="the task's module")
    p.add_argument("--spec", metavar="FILE",
                   help="the interface description (JSON; default: derived from the port "
                   "names; --describe prints the derived one)")
    p.add_argument("--describe", action="store_true",
                   help="print the interface description and the internal FIFOs found, "
                   "and stop")
    p.add_argument("--stream", action="append", metavar="NAME=FILE",
                   help="a stream's words, one hex word a line: an input's words, an "
                   "output's expected words (C simulation's); every stream needs one")
    p.add_argument("--scalar", action="append", metavar="NAME=VALUE",
                   help="a scalar argument's value (every scalar needs one)")
    p.add_argument("--stall", type=float, default=0.3,
                   help="stall probability per cycle on every input valid and output "
                   "ready (default 0.3; 0: only the full-rate run). Stall 0 always runs "
                   "first")
    p.add_argument("--seed", type=int, action="append",
                   help="seed of the stall draws (repeatable: one run per seed; default 1)")
    p.add_argument("--watchdog", type=int, default=2000, metavar="N",
                   help="cycles without any handshake (and without ap_done) while words "
                   "or ap_done are owed that make a deadlock (default 2000; raise it for "
                   "a task that computes longer between transfers)")
    p.add_argument("--max-cycles", type=int, default=1_000_000, metavar="N",
                   help="cycles after ap_start at which a still-active run is a timeout")
    p.add_argument("--detached", action="store_true",
                   help="drive the task as TAPA drives a detached one (invoke<tapa::detach>): "
                        "ap_start held from reset, ap_done not waited for; the run ends "
                        "after the last output word")
    p.add_argument("--gate", action="append", metavar="IN:OUT[:K]",
                   help="offer input IN's frame n+K only after output OUT's frame n was taken "
                        "(K default 1; 0 for a response after its request); auto: the pairs "
                        "by name (cmd/done 1, rsp/req, ack/tok, read_data/read_addr 0; an "
                        "index _<n> must match; an explicit gate on the same pair replaces "
                        "auto's; the report lists the gates applied). A "
                        "task that holds a word until the next input, or reads an answer "
                        "before sending the request, stalls here (docs/verification.md, "
                        "'Two HLS hangs only co-simulation shows')")
    p.add_argument("--producer", action="append", metavar="A,B[:ORDER][@DEPTH]",
                   help="input streams A, B (more with commas) come from one producer that "
                        "writes them in turn (round robin; ORDER: a file of stream names, "
                        "one a word) with blocking writes into a channel of DEPTH words per "
                        "stream (default 2, Vitis HLS's default stream depth; 0: a channel "
                        "that holds none, the next word only after the last was taken): "
                        "a word is written when its channel has room, and the stalls fall "
                        "on the producer as a whole, as an upstream task in the same "
                        "dataflow region feeds them. A deadlock names the stream the "
                        "producer is blocked writing (repeatable: one producer each)")
    p.add_argument("--frame", action="append", metavar="NAME=BIT",
                   help="the last bit of stream NAME's word: its frames end there (default "
                        "every word is a frame)")
    p.add_argument("--incdir", action="append", metavar="DIR",
                   help="an include directory of the sources (an asp export rtl directory "
                        "given as RTL brings its own)")
    p.add_argument("--calls", type=int, metavar="N",
                   help="run N calls back to back; a stream file given once holds one "
                        "call's words (repeated N times), given N times (--stream NAME=FILE "
                        "per call) one call's each; "
                        "with no reset between (ap_start again after each ap_done; a "
                        "detached task or one without control gets each batch after a gap). "
                        "Default 1, 2 with --detached")
    p.add_argument("--vcd", action="store_true",
                   help="also write each run's VCD beside its report (asp trace reads it)")
    p.add_argument("--out", metavar="DIR",
                   help="where stall.json, stall.txt, the bench and the runs go")
    p.add_argument("--json", action="store_true", help="print the record instead of the "
                   "text report")
    p.set_defaults(func=_run)
