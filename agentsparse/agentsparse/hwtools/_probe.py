"""Shared tool-probing helper for the ``check()`` functions."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Sequence
from typing import Any

from .site import tool_path

_VERSION_RE = re.compile(r"\d+\.\d+")


def probe(
    name: str,
    args: Sequence[str] = ("--version",),
    *,
    pattern: str | None = None,
    timeout: int = 30,
    path: str | None = None,
) -> dict[str, Any]:
    """Resolve ``name`` (site config, then PATH; or the given ``path``) and read its
    version string.

    Returns ``{"ok", "path", "version"}``. ``version`` is the first output line
    matching ``pattern`` (default: first line containing a dotted number). A
    tool that resolves but cannot be executed, or whose version call exits non-zero
    without printing a version (a crash, a license failure), is reported as not ok,
    with the reason in ``"error"``: found on disk is not the same as working.
    """
    path = path or tool_path(name)
    if path is None:
        return {"ok": False, "path": None, "version": None}
    from . import launch

    # Some vendor tools (Vitis HLS) write a log into the cwd even for
    # --version; probe from a scratch directory so callers' trees stay clean.
    with tempfile.TemporaryDirectory() as scratch:
        proc = launch.run(name, args, exe=path, timeout=timeout, cwd=scratch)
    if not proc.ran:
        return {"ok": False, "path": path, "version": None, "error": proc.why()[:200]}
    regex = re.compile(pattern) if pattern else _VERSION_RE
    version = next(
        (line.strip() for line in (proc.stdout + proc.stderr).splitlines() if regex.search(line)),
        None,
    )
    if proc.returncode != 0 and version is None:
        tail = " ".join((proc.stderr or proc.stdout).split())[-160:]
        return {"ok": False, "path": path, "version": None,
                "error": f"{' '.join([name, *args])} exited {proc.returncode}: {tail}"}
    return {"ok": True, "path": path, "version": version}
