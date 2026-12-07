"""The deny-list of a public tree (``scripts/release_hygiene.py``), over every tracked file.

Beside the machine and path check (``tests/test_package_hygiene.py``): the workspace path,
a personal conda prefix, internal ids (work and review branches, review, audit, critique
and friction labels, scratch-package names), an owner named by role, secrets, the private GitHub
organisation's URLs, the names of unpublished projects and of the site's machines (held as
digests, so no file names them), and files over 1 MB. No site file is read and nothing is
skipped: it runs in the ``ci`` tier. Every bad example below is built at run time, so
this file passes its own check.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("release_hygiene",
                                               ROOT / "scripts" / "release_hygiene.py")
rh = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("release_hygiene", rh)
_spec.loader.exec_module(rh)

W, R = "w" + "p", "r" + "v"


def _lines(tmp_path: Path, lines: list[str], name: str = "f.txt") -> list[str]:
    (tmp_path / name).write_text("\n".join(lines) + "\n")
    return [h.split(":")[1] for h in rh.deny_problems([name], tmp_path, skip=())]


def test_the_tree_passes_the_release_check():
    """Every tracked file of this repository (the temporary skips are listed in the
    module, each with its reason)."""
    found = rh.deny_problems(rh.files_of(ROOT))
    assert not found, "\n".join(found[:40])


def test_each_deny_pattern_finds_its_form(tmp_path):
    org = "EPIC" + "-RPI"
    bad = ["see ~/" + "Documents/" + "AgentSparse/work/x",            # 1 workspace path
           "PATH=~/" + "miniforge3/envs/x/bin",                   # 2 conda prefix
           f"merged {W}/abc into next",                          # 3 work branch
           f"the {R}_stall review",                              # 4 review branch
           "(" + "review" + " F3: it failed)",                   # 5 review label
           "re-" + "review" + " R2 found it",                     # 6
           "audit" + " 21 item 3",                               # 7
           "tools-" + "critique E21",                            # 8
           "friction" + " F7/F13",                               # 9
           "results in " + "p2" + "C/card/",                     # 10 scratch package
           "as the " + "owner" + " said",                        # 11
           f"git+https://github.com/{org}/torch-model-injector@next",  # 12 org URL
           f"git@github.com:{org}/agentsparse-dev.git",          # 13
           "token: " + "gh" + "p_" + "a" * 36,                   # 14 secret
           "password = " + '"' + "hunter22" + '"']               # 15
    fine = ["a review found that the bench was wrong (2026-11-27)",
            f"https://github.com/{org}/agentsparse and github.com/{org}/agentsparse.git",
            "the miter of two copies; MITER_MODULE = 'asp_seq_miter'",
            "rv_q <= rv_d; dwp/x and a.wp/b", "~/miniforge and ~/conda/envs/x",
            "p2 = 3; P2C is a register", "the owners of a lock"]
    got = _lines(tmp_path, bad + fine)
    assert got == [str(i) for i in range(1, len(bad) + 1)], got


def test_hashed_names_are_found_in_every_form(tmp_path):
    """Made-up names stand in for the stored ones: a word in any case and as a part of a
    compound, a pair of parts, a word in exactly one case, a path component, a numbered
    host and a domain suffix."""
    names = {"word": ["qzproj", "qzone-qztwo"], "Word": ["QZCAPS"], "path": ["qzdir"],
             "host": ["qzhost", "qz-ws"], "domain": ["lab.qz.example"]}
    hashed = {k: frozenset(rh._digest(k, w) for w in ws) for k, ws in names.items()}
    bad = ["from QZProj's estimator", "cases/private-qzproj/x", "the qzone_qztwo work",
           "named QZCAPS here", "~/Documents/QZDIR/notes", "ssh qzhost7 now",
           "on qz-ws12.lab.qz.example", "mail x@lab.qz.example"]
    fine = ["qzcaps in lower case", "QZCAPS_MODULE is an identifier", "qzone alone",
            "qzdir_x/y and a qzdir.sv file", "qzhost without digits", "qz.example"]
    (tmp_path / "f.txt").write_text("\n".join(bad + fine) + "\n")
    got = []
    for i, line in enumerate(bad + fine, 1):
        if rh.hashed_hits(line, hashed):
            got.append(i)
    assert got == list(range(1, len(bad) + 1)), got


def test_the_stored_names_cover_every_kind():
    assert all(rh.HASHED[k] for k in ("word", "Word", "path", "host", "domain"))
    assert all(len(h) == rh.DIGEST_LEN for v in rh.HASHED.values() for h in v)


def test_a_large_file_is_found_and_the_exemptions_are_exact(tmp_path):
    (tmp_path / "big.bin").write_bytes(b"x" * (rh.MAX_BYTES + 1))
    assert any("over" in h for h in rh.deny_problems(["big.bin"], tmp_path))
    for p in rh.LARGE_ALLOWED:  # an exemption never outlives its need
        assert (ROOT / p).stat().st_size > rh.MAX_BYTES, p


def test_check_runs_over_a_directory_that_is_not_a_checkout(tmp_path):
    """The export's use: an assembled tree, no git, a sibling package beside this one."""
    (tmp_path / "agentsparse" / "agentsparse").mkdir(parents=True)
    (tmp_path / "torch-model-injector").mkdir()
    (tmp_path / "agentsparse" / "agentsparse" / "ok.py").write_text("x = 1\n")
    (tmp_path / "torch-model-injector" / "bad.md").write_text(
        "see ~/" + "Documents/" + "AgentSparse/work/y\n")
    hits = rh.check(tmp_path)
    assert hits == ["torch-model-injector/bad.md:1: the workspace path"], hits
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "release_hygiene.py"),
                          str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 1 and "bad.md:1" in out.stdout


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_check_reads_the_tracked_files_of_a_directory_below_the_git_root(tmp_path):
    """The public layout: this package is ``agentsparse/`` of a repository whose root is one
    level up. The check over the package read ``__pycache__/*.pyc`` files the tests had
    written, because only a ``.git`` in the directory itself counted (2026-12-02, the
    export rehearsal)."""
    bad = "see ~/" + "Documents/" + "AgentSparse/work/z\n"
    pkg = tmp_path / "repo" / "pkg"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "tracked.md").write_text(bad)
    (pkg / "__pycache__" / "m.cpython-312.pyc").write_text(bad)
    (pkg / "untracked.md").write_text(bad)
    _git(tmp_path / "repo", "init", "-q")
    _git(tmp_path / "repo", "add", "pkg/tracked.md")
    assert rh.files_of(pkg) == ["tracked.md"]
    assert rh.check(pkg) == ["tracked.md:1: the workspace path"]


def test_check_skips_caches_and_ignored_files_of_a_plain_directory(tmp_path):
    """No git work tree: every file but caches and what a ``.gitignore`` in the directory
    or above it ignores (an exported tree that tests have run in)."""
    bad = "see ~/" + "Documents/" + "AgentSparse/work/z\n"
    top = tmp_path / "tree"
    pkg = top / "pkg"
    for d in ("__pycache__", ".pytest_cache/v", "build", "sub"):
        (pkg / d).mkdir(parents=True)
    (top / ".gitignore").write_text("*.log\nbuild/\n")
    (pkg / ".gitignore").write_text("/local.txt\n")
    for f in ("kept.md", "sub/kept.md", "__pycache__/m.cpython-312.pyc", ".pytest_cache/v/x",
              "run.log", "build/out.txt", "local.txt", "stray.pyc"):
        (pkg / f).write_text(bad)
    (pkg / "sub" / "local.txt").write_text(bad)  # the anchored rule matches only the top
    assert rh.files_of(pkg) == [".gitignore", "kept.md", "sub/kept.md", "sub/local.txt"]
    assert rh.check(pkg) == [f"{p}:1: the workspace path"
                             for p in ("kept.md", "sub/kept.md", "sub/local.txt")]


def test_no_tracked_file_is_ignored_by_the_repositorys_own_rules():
    """A tracked file the repository's .gitignore matches would be dropped by a plain
    ``git add -A`` in a fresh repository made from this tree (four tool-log fixtures were,
    under ``*.log``)."""
    if not (ROOT / ".git").exists():
        import pytest

        pytest.skip("not a git checkout (an exported tree has no index to compare)")
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-ci", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout
    assert out.split() == []
