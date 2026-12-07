"""``asp prove`` in a linked git worktree of a study. Reproduced
2026-11-24 on a scratch clone of a study: the formal record went into the
worktree's own ``results/records.jsonl``, never into another checkout's, and
``--no-record`` (there already) wrote none. What was missing is saying so: the run now
names the file, the main working tree and the ``--no-record`` form."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.verify import prove

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git absent")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x",
                        "PATH": "/usr/bin:/bin"})


@needs_git
def test_a_linked_worktree_is_named_and_the_main_tree_is_not(tmp_path):
    main = tmp_path / "study"
    main.mkdir()
    (main / "study.toml").write_text("[study]\nname = 's'\ntop = 't'\n")
    _git(main, "init", "-q")
    _git(main, "add", ".")
    _git(main, "commit", "-q", "-m", "c")
    assert prove.linked_worktree_note(main) is None
    wt = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", str(wt), "-b", "probe")
    note = prove.linked_worktree_note(wt)
    assert note and str(wt.resolve() / "results" / "records.jsonl") in note
    assert f"main working tree {main.resolve()}" in note and "--no-record" in note


def test_outside_git_there_is_no_note(tmp_path):
    assert prove.linked_worktree_note(tmp_path) is None
