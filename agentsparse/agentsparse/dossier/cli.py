"""``asp dossier``: generate the feasibility report from the records and study documents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentsparse import results
from agentsparse import study as study_mod

from . import audit_tracked, companion_paths, declared, write
from .report import DossierError


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "dossier",
        help="generate the feasibility report from records and the study documents",
        description="Generate the feasibility dossier: a one-page brief (dossier.md: the "
        "study in four lines, the trade-off table of its design points against the "
        "baseline, a plot, the questions answered from the records, what was not shown) "
        "and the audit beside it (audit.md: per question the full evidence, the four links "
        "per module and tier, tier fidelity, the walkthrough index, assumptions, record "
        "health and every record). Every number cites its record.",
    )
    p.add_argument("--out", default="dossier.md", metavar="FILE",
                   help="the brief (Markdown), relative to the study root (default "
                   "dossier.md); the audit is written beside it (audit.md)")
    p.add_argument("--html", action="store_true",
                   help="also write self-contained HTML renderings of both")
    p.add_argument("--public", action="store_true",
                   help="assert the dossier is for public release; refused for a private "
                   "study or one holding private records")
    p.add_argument("--no-lint", action="store_true",
                   help="do not run `asp lint` for the walkthrough section")
    p.add_argument("--stdout", action="store_true",
                   help="print the brief's Markdown instead (then the audit's, with --audit)")
    p.add_argument("--audit", action="store_true", help="with --stdout: print the audit")
    p.add_argument("--include-superseded", action="store_true",
                   help="also put records superseded by a later design revision (asp "
                   "results supersede) in the tables; by default they are counted and "
                   "listed in the appendix only")
    p.set_defaults(func=handler)


def handler(args: argparse.Namespace) -> int:
    try:
        root = study_mod.find_root()
        if args.stdout:
            from . import build, markdown
            d = build(root, lint=not args.no_lint, public=args.public,
                      include_superseded=args.include_superseded)
            text = markdown(d.audit if args.audit else d.brief)
            sys.stdout.write(declared.scrub_paths(text, Path(root).resolve()))
            return 0
        out = Path(args.out)
        if not out.is_absolute():
            out = root / out
        files = write(root, out, html=args.html, lint=not args.no_lint, public=args.public,
                      include_superseded=args.include_superseded)
    except DossierError as exc:
        print(f"asp dossier: {exc}", file=sys.stderr)
        return 1
    except (study_mod.StudyError, results.RecordError) as exc:
        print(f"asp dossier: {exc}", file=sys.stderr)
        return 2
    for f in files:
        print(f"wrote {f}")
    audit = companion_paths(out)[0]
    if audit_tracked(root, audit):
        print(f"note: {audit.name} is tracked by git; it is generated and large, keep it out: "
              f"`git rm --cached {audit.name}` and add `{audit.name}` (and `audit.html`) to "
              ".gitignore (the template's .gitignore has them)")
    return 0
