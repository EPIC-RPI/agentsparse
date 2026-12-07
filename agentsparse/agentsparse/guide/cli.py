"""``asp next``: the next sensible step of a study and the command for it; ``asp skill``:
the study's skills and operating procedure, served by the package (:mod:`.skills`)."""

from __future__ import annotations

import argparse
import json

from . import read, render, steps


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "next",
        help="read the study's state and print the next step and its command",
        description="Read the study's state (brief and contract status, lint, which tiers "
        "have records at the base point, stale and failed records, missing baseline pairs, "
        "unanswered questions) and print the next sensible step with its command. "
        "Deterministic: no model calls, no tool runs beyond lint.",
    )
    p.add_argument("--all", action="store_true", help="list every open step, not the first six")
    p.add_argument("--no-lint", action="store_true", help="do not run lint")
    p.add_argument("--json", action="store_true", help="print the state and steps as JSON")
    p.set_defaults(func=handler)
    sk = sub.add_parser(
        "skill", help="the study skills and AGENTS.md, served by the installed package",
        description="List, print or locate a skill (the text every study reads), print the "
        "operating procedure, or bring a study's AGENTS.md and .claude/skills pointers in "
        "step with the package.")
    ss = sk.add_subparsers(dest="skill_cmd", metavar="<list|show|path|rules|sync|check>")
    ss.add_parser("list", help="name every skill with its description")
    show = ss.add_parser("show", help="print a skill (or one of its files)")
    show.add_argument("name")
    show.add_argument("file", nargs="?", help="a file beside SKILL.md (idioms.md)")
    path = ss.add_parser("path", help="print the file of a skill in the package")
    path.add_argument("name")
    ss.add_parser("rules", help="print the study operating procedure (AGENTS.md)")
    ss.add_parser("sync", help="rewrite this study's AGENTS.md and skill pointers from the "
                  "package and remove pointers to retired skills")
    ss.add_parser("check", help="list what in this study differs from the package, and "
                  "report card commands its .claude/settings.json lets run unasked, allow "
                  "rules that can wrap any command and the reference's ask and deny rules "
                  "it lacks (exit 1; nothing is written)")
    sk.set_defaults(func=skill_handler)


def skill_handler(args: argparse.Namespace) -> int:
    import sys

    from agentsparse import study as study_mod

    from . import skills

    cmd = args.skill_cmd or "list"
    try:
        if cmd == "list":
            for s in skills.skills():
                print(f"{s.name:<16} {s.description}")
        elif cmd == "show":
            sys.stdout.write(skills.text(args.name, args.file))
        elif cmd == "path":
            print(skills.get(args.name).path)
        elif cmd == "rules":
            sys.stdout.write(skills.rules())
        else:
            root = study_mod.find_root()
            if cmd == "sync":
                for f in skills.sync(root):
                    print(f"wrote {f.relative_to(root)}" if f.exists() else
                          f"removed {f.relative_to(root)}")
                return 0
            found = skills.drift(root)
            for line in found:
                print(line)
            # the permission rules: reported only, never written (they are the study's own)
            rules = skills.permission_drift(root)
            for line in rules:
                print(line)
            print(f"asp skill check: {len(found)} difference(s) from the package"
                  + (f"; {len(rules)} permission finding(s) against the reference rules "
                     "(reported only: no tool changes an existing study's "
                     ".claude/settings.json)" if rules else ""))
            return 1 if found or rules else 0
    except skills.SkillError as exc:
        print(f"asp skill: {exc.args[0]}", file=sys.stderr)
        return 2
    except study_mod.StudyError as exc:
        print(f"asp skill: {exc}", file=sys.stderr)
        return 2
    return 0


def handler(args: argparse.Namespace) -> int:
    state = read(lint=not args.no_lint)
    found = steps(state)
    if args.json:
        print(json.dumps({"state": state.to_dict(), "steps": [s.to_dict() for s in found]},
                         indent=2, default=str))
    else:
        print(render(state, found, limit=10_000 if args.all else 6))
    return 0 if state.study is not None else 2
