"""``asp``: the single command-line entry point (docs/contracts/study.md).

Each subcommand lives in its own subpackage and registers itself: this module imports
``agentsparse.<name>.cli`` for every name in ``SUBPACKAGES`` and calls its
``register(subparsers)``. A subpackage that is absent is skipped, so components can be
developed and merged independently. ``register`` adds one or more parsers and sets
``func=handler`` on each, where ``handler(args) -> int`` returns the exit code.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

SUBPACKAGES = (
    "flow",  # check, new, regress, sweep, synth
    "lint",  # lint
    "results",  # results
    "asic",  # asic
    "verify",  # gls, mutate, equiv
    "harness",  # harness sim|init, deploy build|status|run
    "harness.replay",  # replay cells|characterize|synthetic|run|table
    "harness.lib",  # lib list|find|show|snippet|verify
    "bridge",  # bridge info|check|slice, --replay on regress/sweep
    "project",  # project
    "memplan",  # memplan
    "dossier",  # dossier
    "hwdoc",  # doc
    "guide",  # next
    "foreign",  # xclbin info|check|run|record
    "export",  # export rtl|cmodel
    "floorplan",  # floorplan calibrate|solve|apply
    "kernel",  # kernel streams check|emit, kernel units
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="asp", description=__doc__.split("\n\n")[0])
    parser.add_argument("-C", dest="chdir", metavar="DIR", help="run as if started in DIR")
    from agentsparse import __version__

    parser.add_argument("--version", action="version", version=f"asp {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name in SUBPACKAGES:
        try:
            module = importlib.import_module(f"agentsparse.{name}.cli")
        except ModuleNotFoundError as exc:
            # Only "this subpackage is not installed yet" is skipped; a broken import
            # inside an existing subpackage must surface.
            if exc.name in (f"agentsparse.{name}", f"agentsparse.{name}.cli"):
                continue
            raise
        module.register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # where the caller stands: a relative output path names a place from there, not from
    # the -C directory (2026-11-27: asp -C <study> export --out x wrote into the study)
    args.caller_cwd = os.getcwd()
    if args.chdir:
        os.chdir(args.chdir)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    # the study's sources as this run begins: its records are dirty by that state (results.md)
    from agentsparse.results.records import start_run

    start_run(os.getcwd(), fresh=True)  # each command is a run of its own
    _pin_warning()
    from agentsparse.bridge.errors import BridgeError
    from agentsparse.study import SiteConfigError

    started = _records_size()
    try:
        code = int(args.func(args) or 0)
    except SiteConfigError as exc:  # a site value no command can use: one line, no traceback
        print(f"asp: SITE CONFIG ERROR: {exc}")
        return 2
    except BridgeError as exc:  # the optional injector absent, a capture or spec unusable
        print(f"asp: {exc}")
        return 2
    _control_note(started)
    return code


def _records_size() -> tuple[str, int] | None:
    """The study's records file and its size as the run begins (what it appends follows)."""
    from agentsparse import study as study_mod
    from agentsparse.results import records_path

    try:
        path = records_path(study_mod.find_root())
        return str(path), path.stat().st_size if path.is_file() else 0
    except Exception:  # noqa: BLE001 - no study here: no note
        return None


def _control_note(started: tuple[str, int] | None) -> None:
    """After a run recorded under a declared negative control's variant (study.toml
    [[negative_control]]): one line saying whether its failures are the declared catch.
    The exit code stays the run's own (it did fail); the line tells a script, or a reader,
    an expected catch from a break (2026-11-27: such a run printed only "2 run(s) failed")."""
    import json

    from agentsparse import study as study_mod
    from agentsparse.flow.records import labels
    from agentsparse.results import controls as ctl

    if started is None:
        return
    try:
        variant = labels()[1]
        if not variant:
            return
        st = study_mod.load()
        decl = ctl.declared_quiet(st.raw)
        if variant not in decl:
            return
        with open(started[0], "rb") as fh:  # the lines this run appended
            fh.seek(started[1])
            rows = [json.loads(x) for x in fh.read().splitlines() if x.strip()]
        mine = [r for r in rows if isinstance(r, dict) and ctl.is_control(r, decl)
                and r.get("variant") == variant]
    except Exception:  # noqa: BLE001 - a note after the run never breaks the run
        return
    if not mine:
        return
    # the rule asp next and the dossier apply (results.controls.verdicts): this run's
    # records beside the design's own, so that a check the unmodified design fails too at
    # the same point is not called a catch here and NOT CAUGHT on the next command
    try:
        from agentsparse import results

        design = [r for r in results.active(results.load(started[0], check=False))
                  if not ctl.is_control(r, decl)]
    except Exception:  # noqa: BLE001 - without the design's records: this run's alone
        design = []
    (v,) = ctl.verdicts(design + mine, {variant: decl[variant]})
    head = f"asp: declared negative control {variant}: "
    if v.caught:
        print(head + f"{len(v.caught)} of the {len(mine)} record(s) this run wrote are a "
              "check's failure, as the control declares: it is CAUGHT here"
              + (f" ({len(v.unconfirmed)} unconfirmed: no clean run of the same check on the "
                 "unmodified design at the same point and commit)" if v.unconfirmed else "")
              + " (the exit code is the run's own: the run did fail)")
    elif v.design_fails:
        print(head + "a check failed in this run, but the unmodified design fails the same "
              "check too at the same point: the control shows nothing here (asp next says "
              "what to do)")
    else:
        print(head + f"none of the {len(mine)} record(s) this run wrote is a check's "
              "failure: NOT CAUGHT by this run (asp next says what that means)")


def _pin_warning() -> None:
    """A study pinned to a framework commit (study.toml [study] framework) that this
    framework is not: said on every command, since its records will be refused."""
    from agentsparse import study as study_mod
    from agentsparse.results.records import framework_pin

    try:
        why = framework_pin(study_mod.load())
    except (study_mod.StudyError, OSError):
        return
    if why:
        print(f"[asp] WARNING: {why}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
