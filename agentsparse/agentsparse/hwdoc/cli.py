"""``asp doc``: the design browser, generated from the hardware."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentsparse import exits
from agentsparse import study as study_mod


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "doc",
        help="FROZEN (bug fixes only): generate the design browser (one HTML page) from "
        "the elaborated hardware",
        description="FROZEN: bug fixes only (docs/archived.md). Write a self-contained HTML "
        "design browser: block diagrams derived from yosys's elaboration at the study's "
        "parameters, each module's header tags, source, golden function, testbench and "
        "records, and the walkthrough prose with every backticked reference checked "
        "against the design. Outside a study, give --sources and --top.")
    p.add_argument("--out", default=None, metavar="FILE",
                   help="output page (default: design.html in the study root; doc.html in "
                   "the current directory with --sources)")
    p.add_argument("--set", action="append", default=[], metavar="K=V",
                   help="parameter override for the page's point (as asp regress)")
    p.add_argument("--check", action="store_true",
                   help="write nothing; list unresolved prose references and header tags "
                   "that disagree with the design; exit 1 when there are any. It elaborates "
                   "the design and synthesizes nothing, unless the study has a guided tour "
                   "(tour.toml: its claims are checked on the design browser's logic views) "
                   "or --waves is given")
    p.add_argument("--core", action="store_true",
                   help="with --check: the core check only, even with a tour.toml (its "
                   "claims are then not checked; a large design's logic views take long)")
    p.add_argument("--public", action="store_true",
                   help="assert the page is for public release; refused for a private study "
                   "or one holding private records")
    p.add_argument("--harness-cell", metavar="SIDECAR",
                   help="replay harness: also elaborate the replay core with this cell "
                   "(a library cell name or a sidecar .toml) and document it")
    p.add_argument("--layout", choices=("auto", "dot", "layered"), default="auto",
                   help="diagram placement: Graphviz dot when present (auto), or the "
                   "built-in layered layout")
    p.add_argument("--waves", action="store_true",
                   help="run each module's testbench once more with a VCD trace (seeded, "
                   "reused while its inputs are unchanged) and add a waveform per test, tied "
                   "to the block and state diagrams; with --check, also report traces that "
                   "disagree with a machine-readable Latency: tag")
    p.add_argument("--export-dir", metavar="DIR",
                   help="where the standard-viewer exports go (default build/hwdoc/export: "
                   "yosys JSON per module; with --waves, GTKWave and Surfer save files)")
    p.add_argument("--no-ext-schematic", action="store_true",
                   help="do not run the site's netlistsvg even when site.json names one")
    p.add_argument("--keep-vcd", type=int, metavar="MB", default=None,
                   help="keep traces up to this size for the waveform viewers (default 256)")
    p.add_argument("--no-stale", action="store_true",
                   help="skip the staleness check of the records shown (faster)")
    p.add_argument("--sources", nargs="+", metavar="FILE",
                   help="document these RTL files instead of a study")
    p.add_argument("--top", help="top module (with --sources)")
    p.add_argument("-I", "--include-dir", action="append", default=[], metavar="DIR",
                   help="include directory (with --sources)")
    p.add_argument("--title", help="page title (with --sources)")
    exits.add_strict(p)
    p.set_defaults(func=handler)


def handler(args: argparse.Namespace) -> int:
    from . import export_site
    from .inputs import DocError, Inputs, NoHardware, ToolAbsent, study_inputs

    try:
        if args.sources:
            if not args.top:
                print("asp doc: --sources needs --top", file=sys.stderr)
                return 2
            out = Path(args.out or "doc.html").resolve()
            from agentsparse.harness import lib

            # the library sources the design uses (a vendored cell and its packages)
            srcs = lib.with_library([Path(s).resolve() for s in args.sources])
            inp = Inputs(sources=[Path(s).resolve() for s in srcs], top=args.top,
                         include_dirs=[Path(d).resolve() for d in args.include_dir],
                         title=args.title or args.top, work=out.parent / "build" / "hwdoc",
                         engine=args.layout, out=out)
            site = _site(inp, args)
        else:
            root = study_mod.find_root()
            out = Path(args.out) if args.out else root / "design.html"
            if not out.is_absolute():
                out = (Path.cwd() / out).resolve()
            inp = study_inputs(root, study_mod.parse_sets(args.set),
                               harness_cell=args.harness_cell)
            inp.public, inp.engine, inp.out = args.public, args.layout, out
            inp.waves, inp.check_stale, inp.keep_vcd_mb = (args.waves, not args.no_stale,
                                                          args.keep_vcd)
            site = _site(inp, args)
    except NoHardware as exc:  # a phase before the modules: a state, not a failure
        print(f"asp doc: {exc}")
        return 0
    except ToolAbsent as exc:  # nothing ran: a gap, exit 3 (1 with --strict)
        print(f"asp doc: SKIPPED: {exc}", file=sys.stderr)
        return exits.code(True, True, getattr(args, "strict", False))
    except (DocError, study_mod.StudyError) as exc:
        print(f"asp doc: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, DocError) else 2
    if args.check:
        if not _is_page(site):  # the core check: say what it did not check
            for note in site.notes:
                print(f"asp doc --check: note: {note}", file=sys.stderr)
        for p in site.problems:
            text = f" `{p.text}`" if p.text else ""
            print(f"{p.where}:{text} {p.reason}")
        n = len(site.problems)
        print(f"asp doc --check: {len(site.modules)} modules, {n} problem(s)"
              + _tour_line(site) + f"; nothing written (run without --check to write "
              f"{out.name})")
        return 1 if n else 0
    try:
        ex = export_site(site, out, Path(args.export_dir) if args.export_dir else None,
                         schematics=not args.no_ext_schematic)
    except OSError as exc:
        print(f"asp doc: the exports could not be written: {exc}", file=sys.stderr)
        return 1
    for note in ex.notes:
        print(f"asp doc: {note}", file=sys.stderr)
    from agentsparse import browser

    page = browser.render(site)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    kb = len(page.encode()) / 1024
    print(f"wrote {out} ({len(site.modules)} modules, {kb:,.0f} KiB"
          f"{', ' + str(len(site.problems)) + ' check problem(s)' if site.problems else ''})"
          + _tour_line(site))
    print(f"exports in {ex.root}" + (f" (schematics by {ex.netlistsvg})" if ex.netlistsvg
                                      else ""))
    return 0


def _is_page(site: object) -> bool:
    """``site`` is the design browser's (not the core check's report)."""
    from .check import Report

    return not isinstance(site, Report)


def _site(inp, args: argparse.Namespace):  # noqa: ANN001, ANN202 - Inputs -> Site | Report
    """``--check``: the browser's build when installed, else the core check; a page:
    the browser's build (BrowserAbsent, a gap, without it)."""
    from . import _browser, check_inputs

    if args.check:
        return check_inputs(inp, waves=inp.waves, browser=False if args.core else None)
    browser = _browser()
    site = browser.build(inp)
    if inp.waves:
        browser.attach_waves(site, inp)
    return site


def _tour_line(site: object) -> str:
    tour = getattr(site, "tour", None)
    if tour is None:
        return ""
    c = tour.counts()
    out = f"; tour: {len(tour.steps)} step(s), {c['ok']} claim(s) checked"
    if c["fail"] or c["error"]:
        out += f", {c['fail'] + c['error']} failing"
    if c["trace"]:
        out += f", {c['trace']} on the trace not checked (add --waves)"
    return out
