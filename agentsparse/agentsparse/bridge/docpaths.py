"""The file a torch-model-injector document names: one rule for every reader.

Since 2026-12-02 the injector names the files a result document or capture manifest cites
relative to the document's own directory where the file lies in the document's study or
git work tree (``injector.shared_spec.path``, ``reference_spec.path``, ``stream_stats``,
``backend_artifact``, a capture's ``spec.path`` and ``source.text_file``), and absolute
otherwise; documents written before name every file absolutely. Its record blocks name
artifacts relative to the study root, which is how ``asp results import`` reads them
(``bridge.evidence``), not through this module.

A copy of a document under ``results/imported/`` (``asp results import`` copies a document
from outside the study there, byte for byte, so its SHA-256 still names it) keeps the
relative paths of the directory it was written in, which mean nothing beside the copy:
its relative names are not resolved (``None``), and a reader falls back to what it does
without the file (the spec the record cites, the document's copy of the spec's content).
Its absolute names are read as written, as before.
"""

from __future__ import annotations

import os
import posixpath
from pathlib import Path, PurePosixPath

#: where ``asp results import`` copies a document from outside the study (evidence.IMPORTED)
IMPORTED = ("results", "imported")


def is_imported_copy(doc: str | Path) -> bool:
    """Whether ``doc`` (a path, tracked or on disk) is a copy made by the import."""
    return PurePosixPath(str(doc)).parent.parts[-len(IMPORTED):] == IMPORTED


def named_path(doc: str | Path, named: str | None) -> str | None:
    """The file that ``doc`` (the document's path: relative to a study root, as git
    tracks it, or on disk) names with ``named``: an absolute name (or ``~/...``) as
    written; a relative one joined to the document's directory and normalised; ``None``
    for an empty name and for a relative name in an imported copy (module docstring)."""
    if not named:
        return None
    named = str(named)
    if named.startswith("~"):
        named = os.path.expanduser(named)
    if PurePosixPath(named).is_absolute():
        return named
    if is_imported_copy(doc):
        return None
    return posixpath.normpath(posixpath.join(posixpath.dirname(str(doc)), named))
