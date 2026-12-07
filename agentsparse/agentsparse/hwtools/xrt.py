"""XRT on this host: the tool version (``check``) and the result line a card host program
prints (``parse_result_line``).

A host program of a harness (``harness/*/host/run_point.py``) runs one point per process,
ending with a single line ``RESULT {json}`` on stdout; only the last such line counts.
``check()`` reports the ``xbutil`` version and never touches a device.
"""

from __future__ import annotations

import json
from typing import Any

from ._probe import probe

RESULT_PREFIX = "RESULT "


def check() -> dict[str, Any]:
    return probe("xbutil", ["--version"], pattern=r"Version")


def parse_result_line(output: str) -> tuple[dict[str, Any] | None, str | None]:
    """The JSON of the last ``RESULT `` line in ``output``, or ``(None, why)``."""
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                parsed = json.loads(line[len(RESULT_PREFIX) :])
            except json.JSONDecodeError as exc:
                return None, f"malformed RESULT line: {exc}"
            if not isinstance(parsed, dict):
                return None, "RESULT line is not a JSON object"
            return parsed, None
    return None, "no RESULT line in host output"


_parse_result_line = parse_result_line  # the name harness/cli.py and the slices runner use
