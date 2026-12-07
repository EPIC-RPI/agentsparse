"""Run provenance: everything a reader needs to know whether two results are comparable."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

from . import __version__


def _dist_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              timeout=5, check=True).stdout
    except Exception:  # noqa: BLE001 - provenance must never break a run
        return None


#: the directory holding the package: the injector's own checkout, or its directory in a
#: repository that holds more (the public single repository: ``torch-model-injector/``)
PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def checkout_state(root: str | Path | None = None) -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of the git work tree holding the package directory ``root``
    (default :data:`PACKAGE_ROOT`): the short commit and whether a tracked file under
    ``root`` differs from it. The repository may be the injector's own or one that holds
    it as a directory (``.git`` above ``root``); a change elsewhere in that repository
    (the framework beside it) does not count. Untracked files (spec files, result
    directories) do not count as dirty. ``(None, None)``, silently, outside git, when git
    fails, or when the repository does not track the package (an untracked copy: its
    commit says nothing about this code)."""
    root = Path(root) if root is not None else PACKAGE_ROOT
    commit = (_git(root, "rev-parse", "--short", "HEAD") or "").strip()
    if not commit:
        return None, None
    if not (_git(root, "ls-files", "--", "torch_model_injector/__init__.py") or "").strip():
        return None, None
    status = _git(root, "status", "--porcelain", "--untracked-files=no", "--", ".")
    if status is None:
        return None, None
    return commit, bool(status.strip())


#: the checkout when this module was first imported: the code the process runs (an
#: evaluation started before a commit or merge in the same checkout keeps this state)
STARTUP_STATE: tuple[str | None, bool | None] = checkout_state()


def injector_commit() -> str | None:
    """The checkout's commit with ``+dirty`` appended when a tracked file is modified (the
    form documents carried before 2026-11-21), or None."""
    commit, dirty = checkout_state()
    return None if commit is None else commit + ("+dirty" if dirty else "")


def study_start(*places: str | Path | None) -> dict[str, Any] | None:
    """The study an evaluation runs against, as the run begins: the first of ``places``
    (directories: the shared spec's, then the working directory; a spec reached through a
    symbolic link counts for the study it really lies in) inside a study (a ``study.toml``
    at or above it) whose ``study.toml`` git tracks; a study in a repository that does not
    track it (an ignored or untracked directory of a larger repository) gives none, so
    that repository's commit is never taken for the study's. ``{"root", "commit",
    "dirty", "path", "start"}``: the short commit, whether a study source differs from it
    by the hardware framework's own rule (``agentsparse.results.records.source``: prose,
    ``results/``, ``build/`` and housekeeping are no sources; an untracked source counts)
    when agentsparse is importable, else ``dirty`` None (unknown), and ``path`` the study's
    directory inside its repository (``.`` when the study is the repository), with which
    the framework's import tells this study from another of the same repository. None
    outside a study or git. Never prints, never raises."""
    from .docpaths import study_root

    for place in places:
        if place is None:
            continue
        try:
            root = study_root(place)
        except OSError:
            continue
        if root is None:
            continue
        commit = (_git(root, "rev-parse", "--short", "HEAD") or "").strip()
        if not commit or not (_git(root, "ls-files", "--", "study.toml") or "").strip():
            continue
        prefix = (_git(root, "rev-parse", "--show-prefix") or "").strip().rstrip("/")
        where = prefix or "."
        records = _framework_records()
        start = None
        if records is not None:
            try:
                start = records.source(root)
            except Exception:  # noqa: BLE001 - provenance must never break a run
                start = None
        if start is not None and start.get("commit"):
            return {"root": root, "commit": start["commit"], "dirty": start.get("dirty"),
                    "path": where, "start": start}
        return {"root": root, "commit": commit, "dirty": None, "path": where, "start": None}
    return None


def study_meta(start: dict[str, Any] | None) -> dict[str, Any]:
    """``_run_meta.study_commit``, ``study_dirty`` and ``study_path`` of a run that began
    at ``start`` (:func:`study_start`), read as the document is written: the commit the run
    began from,
    dirty when a source was modified or untracked when it began, is so now, or was
    committed during the run (the framework's ``records.during``, the rule of its own
    records). ``study_dirty`` is left out when it cannot be told (agentsparse not
    importable): the framework's import then records the dirtiness as unknown. Empty
    outside a study."""
    if not start:
        return {}
    out: dict[str, Any] = {"study_commit": start["commit"], "study_path": start["path"]}
    records = _framework_records()
    if records is not None and start.get("start") is not None:
        try:
            src = records.during(start["start"], records.source(start["root"]), start["root"])
            if isinstance(src.get("dirty"), bool):
                out["study_dirty"] = src["dirty"]
        except Exception:  # noqa: BLE001 - provenance must never break a run
            pass
    return out


def _framework_records() -> Any:
    """``agentsparse.results.records`` (the record writer's dirty rule), or None."""
    import importlib
    import importlib.util

    try:
        if importlib.util.find_spec("agentsparse") is None:
            return None
        return importlib.import_module("agentsparse.results.records")
    except Exception:  # noqa: BLE001
        return None


def code_state(path: str | Path) -> dict[str, Any]:
    """The code under ``path`` (a policy file or plugin tree loaded with ``--policy-path``):
    ``sha256`` over every ``*.py`` file's relative name and bytes (``files`` of them;
    ``__pycache__`` skipped), and the git ``commit`` and ``dirty`` flag (a tracked file
    under ``path`` modified, or a file there the commit does not hold) of the checkout
    holding it. ``git``: ``tracked``, ``untracked`` (inside a repository that tracks none of
    these files, such as a copy: no commit, no dirty flag) or ``none`` (outside git). The
    hash names the code whichever checkout or copy it came from."""
    import hashlib

    p = Path(path).expanduser().resolve()
    root = p if p.is_dir() else p.parent
    files = sorted(f for f in (p.rglob("*.py") if p.is_dir() else [p])
                   if "__pycache__" not in f.parts)
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        try:
            h.update(f.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
        h.update(b"\0")
    commit = (_git(root, "rev-parse", "--short", "HEAD") or "").strip() or None
    dirty = None
    git = "none"  # not inside a git checkout
    if commit:
        listed = _git(root, "ls-files", "--full-name", "--", str(p))
        top = (_git(root, "rev-parse", "--show-toplevel") or "").strip()
        tracked = {Path(top, f).resolve() for f in (listed or "").splitlines() if f}
        if not tracked & set(files):  # a copy the enclosing repository does not track:
            commit, git = None, "untracked"  # its HEAD says nothing about this code
        else:
            git = "tracked"
            status = _git(root, "status", "--porcelain", "--untracked-files=no", "--", str(p))
            dirty = None if status is None else bool(status.strip())
            if not set(files) <= tracked:
                dirty = True  # files the commit does not hold are part of the code
    return {"path": str(p), "sha256": h.hexdigest(), "files": len(files), "commit": commit,
            "dirty": dirty, "git": git}


def framework_version() -> str | None:
    """The hardware framework (agentsparse) this process would run, in the form its record
    writer stamps (``agentsparse.results.records.package_version``): ``__version__`` plus
    the checkout's short commit, ``.dirty`` when a tracked file differs from it
    (``0.2.0.dev0+abc1234``, ``0.2.0.dev0+abc1234.dirty``); the plain ``__version__``
    outside git; ``None`` when agentsparse is not importable. Read fresh on every call
    (``Evaluator.run`` reads it at a run's start and end: they differ when the framework
    moved mid-run). Only ``agentsparse/__init__.py`` is imported."""
    import importlib
    import importlib.util

    try:
        if importlib.util.find_spec("agentsparse") is None:
            return None
        mod = importlib.import_module("agentsparse")
    except Exception:  # noqa: BLE001
        return None
    version = str(getattr(mod, "__version__", "") or "")
    if not version or not getattr(mod, "__file__", None):
        return version or None
    root = Path(mod.__file__).resolve().parent.parent  # the checkout (or worktree)
    sha = (_git(root, "rev-parse", "--short", "HEAD") or "").strip()
    if not sha or "+" in version:
        return version
    status = _git(root, "status", "--porcelain", "--untracked-files=no", "--", ".")
    dirty = status is None or bool(status.strip())
    return f"{version}+{sha}{'.dirty' if dirty else ''}"


#: Set to ``1`` (``true``, ``yes``) to stamp this machine's host name into
#: ``_run_meta.host``; otherwise a document says :data:`HOST_UNRECORDED`, so result files
#: copied into a repository or a report do not name the machine (docs/CLI.md, "Result
#: document schema").
HOST_ENV = "TMI_RECORD_HOST"
HOST_UNRECORDED = "unrecorded"


def host() -> str:
    """``_run_meta.host``: the host name when :data:`HOST_ENV` asks for it, else
    :data:`HOST_UNRECORDED`."""
    if os.environ.get(HOST_ENV, "").strip().lower() in ("1", "true", "yes"):
        return socket.gethostname()
    return HOST_UNRECORDED


def provenance(device: str | None = None,
               state: tuple[str | None, bool | None] | None = None) -> dict[str, Any]:
    """Versions, host (opt-in: :func:`host`) and GPU, and the injector's checkout:
    ``torch_model_injector_commit`` (the bare short commit) and
    ``torch_model_injector_dirty`` (a tracked file modified).
    ``state`` is a ``checkout_state()`` read earlier: ``Evaluator.run`` passes
    ``STARTUP_STATE`` (read when the process imported the evaluator, before any run), so
    a commit or merge during a long evaluation does not relabel it."""
    import torch  # here, not at the top: the study and checkout helpers are torch-free

    commit, dirty = checkout_state() if state is None else state
    gpu = None
    if torch.cuda.is_available():
        idx = 0
        if device and device.startswith("cuda:"):
            idx = int(device.split(":", 1)[1])
        try:
            gpu = torch.cuda.get_device_name(idx)
        except Exception:  # noqa: BLE001
            gpu = None
    return {
        "torch_model_injector": __version__,
        "torch_model_injector_commit": commit,
        "torch_model_injector_dirty": dirty,
        "torch": torch.__version__,
        "transformers": _dist_version("transformers"),
        "lm_eval": _dist_version("lm_eval") or _dist_version("lm-eval"),
        "python": platform.python_version(),
        "host": host(),
        "gpu": gpu,
    }
