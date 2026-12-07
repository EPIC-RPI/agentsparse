"""``asp synth --rev REV``: synthesize (or place and route, ``--impl``) an older revision of
the study without touching its working tree.

The revision is checked out as a detached git worktree of the study's repository under
``build/rev/<short sha>/`` (reused while it sits at that commit; ``build/`` is ignored, so
the study's tree and its dirty check do not see it). The flow runs there, on that
revision's RTL, generated headers, ``model/config.py`` and ``study.toml``; the records go
into the study's own ``results/records.jsonl``, each with ``source.commit`` the revision's
commit (clean: a checkout holds exactly what the commit does) and a note naming it. The
harness library cells (``asp_*``, the vendored ones) are the package's current files, as
in any run; ``source.package_sources`` names them with their digests.

``asp equiv`` reads one revision's ``hw/rtl`` with ``git show``; synthesis needs the whole
study, hence a checkout. ``git worktree remove build/rev/<sha>`` (or deleting ``build/``
and ``git worktree prune``) clears one.
"""

from __future__ import annotations

from pathlib import Path

from agentsparse.hwtools import launch

REV_DIR = Path("build") / "rev"


class RevError(ValueError):
    """The revision cannot be checked out (no git, no such commit, a stale checkout)."""


def _git(root: Path, *args: str) -> str:
    r = launch.git(list(args), cwd=root, timeout=120)
    if r.returncode != 0:
        raise RevError(f"git {' '.join(args)}: {r.output.strip()[-300:]}")
    return r.stdout.strip()


def checkout(root: str | Path, rev: str) -> tuple[Path, str]:
    """The study at ``root`` as of revision ``rev`` (a commit, tag or branch): a detached
    worktree under ``build/rev/<short sha>/``, made once and reused. Returns its directory
    and the short commit."""
    root = Path(root).resolve()
    top = Path(_git(root, "rev-parse", "--show-toplevel")).resolve()
    sha = _git(root, "rev-parse", "--verify", f"{rev}^{{commit}}")
    short = _git(root, "rev-parse", "--short", sha)
    rel = root.relative_to(top)  # the study may sit below its repository's top
    dest = root / REV_DIR / short
    study = dest / rel
    if dest.is_dir():
        at = _git(dest, "rev-parse", "HEAD") if (dest / ".git").exists() else ""
        if at != sha:
            raise RevError(f"{dest} exists but is not a checkout of {sha[:12]} (git "
                           "worktree remove it, or delete it and run git worktree prune)")
        status = _git(dest, "status", "--porcelain", "--untracked-files=no")
        if status:
            raise RevError(f"{dest}: the checkout of {short} was modified ({status.splitlines()[0]}"
                           " ...): git worktree remove --force it and run again")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git(root, "worktree", "add", "--detach", str(dest), sha)
    if not (study / "study.toml").is_file():
        raise RevError(f"revision {rev} ({short}) has no {rel / 'study.toml'}")
    return study, short


def note(rev: str, short: str, where: Path, root: Path) -> str:
    """The record note naming the revision."""
    try:
        rel = where.resolve().relative_to(Path(root).resolve())
    except ValueError:
        rel = where
    label = rev if rev.startswith(short) else f"{rev} ({short})"
    return f"revision {label}, implemented from its checkout {rel} (asp synth --rev)"
