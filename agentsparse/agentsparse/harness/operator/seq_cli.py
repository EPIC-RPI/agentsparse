"""``asp seq``: listings of the on-card call sequencer's programs and traces
(``model/seq.py``), from the files its runs leave.

    asp seq dis STEM            # an operator-program capture (bridge/opprogram.py)
    asp seq trace FILE [--units a,b,c] [--clk-mhz F]
                                # a run's trace: a JSON file with "trace" (parsed entries,
                                # as Program.run_card returns, or the raw words fastsim reads)
    asp seq record FILE [--to DIR] [--workload W] [--unit U] [--json]
                                # a program run's record (bridge/program_run.py) from its
                                # run document, into the study (results.md "Program runs")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _dis(args: argparse.Namespace) -> int:
    from agentsparse.bridge import opprogram
    from agentsparse.bridge.errors import BridgeError

    from .model import seq as S

    try:
        prog = opprogram.read(args.stem)
    except (BridgeError, OSError) as exc:
        print(f"asp seq dis: {exc}")
        return 2
    lp = prog.manifest["loop"]
    print(f"# {prog.path or args.stem}: units {prog.units}, {len(prog.records())} records, "
          f"{len(prog.table())} table entries, n_eng {prog.manifest.get('n_eng', 0)}; loop "
          f"n_tokens {lp['n_tokens']} entry {lp['entry']} v_init {lp['v_init']} "
          f"v_stride {lp['v_stride']}")
    print(S.disassemble(prog.records(), prog.table(), prog.units))
    return 0


def _entries(doc: Any) -> list[dict[str, int]]:
    from .model import seq as S

    tr = doc.get("trace") if isinstance(doc, dict) else doc
    if isinstance(doc, dict) and tr is None:  # a step-1b style result: {"seq": {"trace"}}
        tr = (doc.get("seq") or {}).get("trace")
    if not tr:
        raise ValueError("no trace in the file (a \"trace\" list of entries or words)")
    if isinstance(tr[0], dict):
        return [{k: int(e[k]) for k in ("call", "unit", "err", "t_start", "t_done", "hash")}
                for e in tr]
    return S.parse_trace([int(w) for w in tr])


def _trace(args: argparse.Namespace) -> int:
    from .model import seq as S

    try:
        doc = json.loads(Path(args.file).read_text())
        entries = _entries(doc)
    except (OSError, ValueError) as exc:
        print(f"asp seq trace: {exc}")
        return 2
    units = args.units.split(",") if args.units else (
        doc.get("units", []) if isinstance(doc, dict) else [])
    clk = args.clk_mhz or (doc.get("clk_mhz") if isinstance(doc, dict) else None)
    print(S.trace_listing(entries, units, float(clk) if clk else None))
    return 0


def _record(args: argparse.Namespace) -> int:
    from agentsparse import study as _study
    from agentsparse.bridge import program_run
    from agentsparse.bridge.errors import BridgeError
    from agentsparse.results import RecordError

    path = Path(args.file)
    try:
        doc = json.loads(path.read_text())
        target = Path(args.to) if args.to else _study.find_root(Path.cwd())
        rec, where = program_run.write(target, doc, path=path, workload=args.workload,
                                       unit=args.unit)
    except (OSError, ValueError, BridgeError, RecordError, _study.StudyError) as exc:
        print(f"asp seq record: {exc}")
        return 2
    if args.json:
        print(json.dumps(rec, indent=1))
    m = rec["metrics"]

    def v(k: str) -> Any:
        return (m.get(k) or {}).get("value")

    print(f"record {rec['id']} -> {where}: {rec['tier']} {rec['link']} unit {rec['unit']}, "
          f"ok {rec['ok']}; calls {v('calls')}, halt {rec['tools']['halt']}, program "
          f"{rec['tools']['program_sha256'][:12]}, gap median {v('gap_cycles_median')} "
          f"cycles, hashes equal {v('hashes_equal')}, bit-exact {v('bit_exact')}")
    return 0 if rec["ok"] else 1


#: the first line of every ``asp seq`` command's --help: the sequencer ships, marked
SEQ_BANNER = "EXPERIMENTAL, FROZEN (known defects: docs/ROADMAP.md, 'Experimental and frozen')"


def register(subparsers: argparse._SubParsersAction) -> None:
    sp = subparsers.add_parser(
        "seq", help="EXPERIMENTAL, FROZEN: on-card call sequencer: program and trace listings",
        description=f"{SEQ_BANNER}. The on-card call sequencer's program and trace "
        "listings; do not rest a study's evidence on it, drive calls from the host.")
    ssub = sp.add_subparsers(dest="seq_command", metavar="<seq-command>")
    d = ssub.add_parser("dis", description=SEQ_BANNER,
                        help="list an operator-program capture's records")
    d.add_argument("stem", help="the capture (<stem>.program.json / .npz)")
    d.set_defaults(func=_dis)
    t = ssub.add_parser("trace", description=SEQ_BANNER,
                        help="list a run's trace, one line per call, with the gaps")
    t.add_argument("file", help="a JSON file with \"trace\" (Program.run_card's result, a "
                   "fastsim program result, or a step-1b result)")
    t.add_argument("--units", help="the kernel's units, comma-separated (default: the file's)")
    t.add_argument("--clk-mhz", type=float, help="kernel clock (default: the file's clk_mhz)")
    t.set_defaults(func=_trace)
    r = ssub.add_parser("record", description=SEQ_BANNER,
                        help="record a program run (one record per run, tier of its backend; "
                        "results.md \"Program runs\")")
    r.add_argument("file", help="the run document (bridge/program_run.py; a step-1b result "
                   "with program.txt beside it is one)")
    r.add_argument("--to", metavar="DIR", help="the study (or records file) to append to "
                   "(default: the study around the working directory)")
    r.add_argument("--workload", help="the record's workload (default: the document's, or its "
                   "file name)")
    r.add_argument("--unit", help="the record's unit (default: the unit(s) the program called)")
    r.add_argument("--json", action="store_true", help="print the record")
    r.set_defaults(func=_record)
    sp.set_defaults(func=lambda a: (sp.print_help(), 2)[1])
