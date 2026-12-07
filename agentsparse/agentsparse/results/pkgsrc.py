"""The package sources a run used, so a record can go stale when one of them changes.

A study's records carry the study commit; framework RTL (a harness shell, a library cell,
a vendored cell) lives in the package and is held by no study commit, and the package
version alone cannot say which of its files a run compiled. Every place that hands HDL to
a tool registers the files (:func:`use`: ``harness.lib.with_library``, the cocotb runner,
the operator kernel's source list, Vivado OOC); ``results.record`` copies the package
files among them into ``source.package_sources`` as ``{path under the package: digest}``
(results.md, "Dirty", amended 2026-11-23), and ``dossier.staleness`` compares each digest
with the file as it is now.

The digest of an HDL file is taken over its token stream with comments removed (the
staleness rule for study HDL), so a comment change in a library cell stales nothing.
Registration is per process and only grows: a record carries every package file the
process handed to a tool before it was written, a superset of what it consumed (it can
go stale for a file it did not use, never miss one it did).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # the agentsparse package
HDL_SUFFIXES = (".sv", ".svh", ".v", ".vh")
DIGEST_HEX = 16

_used: dict[str, str] = {}


def digest(path: str | Path) -> str | None:
    """The digest of ``path`` (comment-free tokens for HDL, the bytes otherwise); ``None``
    when it cannot be read."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError:
        return None
    if p.suffix in HDL_SUFFIXES:
        from agentsparse.dossier.staleness import c_tokens

        data = "\x00".join(c_tokens(data.decode(errors="replace"), p.suffix)).encode()
    return hashlib.sha256(data).hexdigest()[:DIGEST_HEX]


def relative(path: str | Path) -> str | None:
    """``path`` relative to the package root, or ``None`` when it is not a package file."""
    try:
        return Path(path).resolve().relative_to(PACKAGE_ROOT).as_posix()
    except (ValueError, OSError):
        return None


def use(paths: Iterable[str | Path]) -> None:
    """Register the files a tool is about to read. Files outside the package are ignored
    (the study commit holds them); a file already registered keeps its first digest."""
    for path in paths:
        rel = relative(path)
        if rel is None or rel in _used:
            continue
        d = digest(PACKAGE_ROOT / rel)
        if d is not None:
            _used[rel] = d


def used() -> dict[str, str]:
    """The package files registered so far in this process, sorted by path."""
    return dict(sorted(_used.items()))


def reset() -> None:
    """Forget the registrations (tests; a long-lived process starting another run)."""
    _used.clear()


def changes(recorded: dict[str, str]) -> list[tuple[str, str]]:
    """``[(path, what changed)]`` for the files of a record's ``package_sources`` whose
    current digest differs (``"removed"`` when the file is gone)."""
    out: list[tuple[str, str]] = []
    for rel, old in sorted(recorded.items()):
        now = digest(PACKAGE_ROOT / rel)
        if now is None:
            out.append((rel, "removed from the package"))
        elif now != old:
            out.append((rel, "package source changed"))
    return out
