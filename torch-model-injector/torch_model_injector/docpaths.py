"""How a written document names a file: relative where a reader can resolve it, absolute
only where nothing else means anything.

Result documents and capture manifests are committed into studies. An absolute path in
them names one machine's disk (a home directory, a login), so (written 2026-12-02):

- A field of the document (``injector.shared_spec.path``, ``reference_spec.path``,
  ``stream_stats``, ``backend_artifact``, ``_run_meta.policy_paths[].path``, a capture
  manifest's ``spec.path`` and ``source.text_file``) is **relative to the document's own
  directory** (:func:`beside`) when the file lies in the same tree as the document: the
  study holding it (the nearest directory above it with ``study.toml``), else the git work
  tree holding it. A reader resolves it against the document's directory.
- A **record block** (``record``, ``records``: the evidence-record vocabulary) names its
  ``artifacts``, and the paths in its ``note``, **relative to the study root** holding the
  document (:func:`in_record`): that is how ``asp results import`` and the results
  contract read a record's artifacts.
- Anything else stays **absolute**: a file outside the document's study or work tree (a
  model checkpoint, a spec in another checkout), and every path of a document written
  outside any study or git work tree, where no base is shared by writer and reader. The
  framework's importer keeps such paths out of a record's artifacts and writes them
  without the home directory or login (its "Host paths" rule).

Documents written before keep their absolute paths and load as they are: a reader
resolves a relative path against the document's directory and takes an absolute one as
written.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

STUDY_FILE = "study.toml"


def study_root(where: str | Path) -> Path | None:
    """The study holding ``where`` (a directory): the nearest directory at or above it with
    a ``study.toml`` file (the framework's ``study.find_root``), or None."""
    d = Path(where).resolve()
    return next((c for c in (d, *d.parents) if (c / STUDY_FILE).is_file()), None)


def tree_root(where: str | Path) -> Path | None:
    """The tree a document in ``where`` belongs to: its study (:func:`study_root`), else
    the git work tree holding it (the nearest directory with a ``.git`` entry), or None."""
    d = Path(where).resolve()
    return study_root(d) or next((c for c in (d, *d.parents) if (c / ".git").exists()), None)


def _inside(target: Path, root: Path) -> bool:
    try:
        target.relative_to(root)
    except ValueError:
        return False
    return True


def beside(target: str | Path, doc_dir: str | Path) -> str:
    """``target`` as a document in ``doc_dir`` names it: relative to ``doc_dir`` when both
    lie in one tree (:func:`tree_root` of ``doc_dir``), else the absolute path. A path
    that is already relative is returned as it is."""
    if not os.path.isabs(str(target)):
        return str(target)
    t, d = Path(target).resolve(), Path(doc_dir).resolve()
    root = tree_root(d)
    if root is None or not _inside(t, root):
        return str(t)
    return os.path.relpath(t, d)


def in_record(target: str | Path, doc_dir: str | Path) -> str:
    """``target`` as a record block of a document in ``doc_dir`` names it: relative to the
    study root holding the document when the file lies inside that study, else the
    absolute path. A path that is already relative is returned as it is."""
    if not os.path.isabs(str(target)):
        return str(target)
    t = Path(target).resolve()
    root = study_root(doc_dir)
    if root is None or not _inside(t, root):
        return str(t)
    return t.relative_to(root).as_posix()


def resolve(path: str | Path, doc_dir: str | Path) -> Path:
    """The file a document in ``doc_dir`` names: a relative path against ``doc_dir``, an
    absolute one (every document written before 2026-12-02) as written."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(doc_dir) / p


_LINK_PREFIXES = ("record:", "retracts:", "migrates:")


def portable_document(doc: dict[str, Any], doc_dir: str | Path,
                      extra: tuple[str, ...] = ()) -> dict[str, Any]:
    """Rewrite, in place, the paths a result document written to ``doc_dir`` names, by the
    module's rule (fields: :func:`beside`; record blocks: :func:`in_record`). ``extra``:
    absolute paths that the record notes may quote besides the artifacts (the reference
    spec, a checkpoint). Returns ``doc``."""
    inj = doc.get("injector") if isinstance(doc.get("injector"), dict) else {}
    named: list[str] = list(extra)
    shared = inj.get("shared_spec")
    if isinstance(shared, dict):
        for key in ("path", "stream_stats", "backend_artifact"):
            if isinstance(shared.get(key), str):
                named.append(shared[key])
                shared[key] = beside(shared[key], doc_dir)
    ref = inj.get("reference_spec")
    if isinstance(ref, dict) and isinstance(ref.get("path"), str):
        named.append(ref["path"])
        ref["path"] = beside(ref["path"], doc_dir)
    meta = doc.get("_run_meta") if isinstance(doc.get("_run_meta"), dict) else {}
    ckpt = meta.get("compressed_checkpoint")
    if isinstance(ckpt, dict) and isinstance(ckpt.get("path"), str):
        named.append(ckpt["path"])  # quoted in the note; the field itself is left as given
    for entry in meta.get("policy_paths") or []:
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            entry["path"] = beside(entry["path"], doc_dir)
    blocks = [b for b in (doc.get("record"), *(doc.get("records") or []))
              if isinstance(b, dict)]
    seen: set[int] = set()
    for block in blocks:
        if id(block) in seen:
            continue
        seen.add(id(block))
        arts = [str(a) for a in block.get("artifacts") or []]
        named += [a for a in arts if not a.startswith(_LINK_PREFIXES)]
        block["artifacts"] = [a if a.startswith(_LINK_PREFIXES) else in_record(a, doc_dir)
                              for a in arts]
        note = block.get("note")
        if isinstance(note, str):
            for p in sorted({p for p in named if os.path.isabs(p)}, key=len, reverse=True):
                note = note.replace(p, in_record(p, doc_dir))
            block["note"] = note
    return doc
