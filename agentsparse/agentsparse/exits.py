"""Exit codes of the ``asp`` commands that run a tool: the one table (also in
``docs/commands.md``, "Exit codes").

====  ==========  ==================================================================
code  name        meaning
====  ==========  ==================================================================
0     ``OK``      ran, and everything it was asked to check passed
1     ``FAILED``  ran and found a failure; with ``--strict``, also any gap (code 3)
2     ``USAGE``   could not start: bad arguments, no study, a host slot refused
3     ``GAPS``    passed, but a step or check did not run because its tool is absent
                  (``PASSED WITH GAPS``, ``SKIPPED``); nothing that ran failed; also a
                  proof without a verdict, or no property file (``prove``)
====  ==========  ==================================================================

Code 3 is used by ``regress``, ``synth``, ``sweep``, ``lint``, ``asic``, ``gls``,
``mutate``, ``equiv``, ``prove`` and ``doc``; a tool ``hwtools.launch`` does not find maps
to it (``launch.gap_code``). A script that needs every check to have run uses ``--strict``
(or tests for 0); ``asp regress && ...`` stops on a gap.
"""

from __future__ import annotations

import argparse

OK, FAILED, USAGE, GAPS = 0, 1, 2, 3


def code(ok: bool, gaps: bool, strict: bool = False) -> int:
    """The exit code of a run that passed (``ok``) or not, with or without gaps."""
    if not ok:
        return FAILED
    if gaps:
        return FAILED if strict else GAPS
    return OK


def add_strict(p: argparse.ArgumentParser) -> None:
    p.add_argument("--strict", action="store_true",
                   help="a step skipped for a missing tool fails the command (exit 1 "
                   "instead of 3)")
