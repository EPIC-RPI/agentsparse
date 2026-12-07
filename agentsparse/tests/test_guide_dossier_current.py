"""``asp next`` says whether dossier.md is current against its inputs (records, verdict,
brief, contract, decisions) by the fingerprint ``asp dossier`` writes into it: exact in a
fresh clone (every file at checkout time, in no useful order), a shallow clone and a study
inside a larger repository. A dossier written before fingerprints falls back to file
times and says how to make the answer exact."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from agentsparse import dossier, guide
from agentsparse.dossier import inputs

ID = ("-c", "user.name=t", "-c", "user.email=t@t")


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *ID, *args], check=True,
                          capture_output=True, text=True).stdout


def commit(repo: Path, msg: str) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", msg)


def clone(src: Path, dst: Path, *opts: str) -> Path:
    url = f"file://{src}" if opts else str(src)  # --depth needs a URL on a local path
    subprocess.run(["git", "clone", "-q", *opts, url, str(dst)], check=True,
                   capture_output=True)
    return dst


def touch(path: Path, when: float) -> None:
    os.utime(path, (when, when))


def scramble(root: Path, *newest_last: str) -> None:
    """Checkout-like times after now, in this order: the last one named is the newest."""
    t = time.time() + 60
    for i, name in enumerate(newest_last):
        touch(root / name, t + i)


def read(root: Path) -> guide.State:
    return guide.read(root, lint=False)


def state(root: Path) -> str:
    return read(root).dossier


def generate(root: Path) -> bytes:
    dossier.write(root, root / "dossier.md", lint=False)
    return (root / "dossier.md").read_bytes()


def study(tmp_path: Path, *, sub: bool = False) -> tuple[Path, Path]:
    """(repository, study root): the study at the repository's root or, with ``sub``, in
    ``studies/tiny`` of a larger repository; committed, with a verdict and decisions."""
    from test_guide import make_study

    root = make_study(tmp_path / "mk", git=False)
    repo = root
    if sub:
        repo = tmp_path / "repo"
        (repo / "studies").mkdir(parents=True)
        shutil.move(str(root), str(repo / "studies" / "tiny"))
        root = repo / "studies" / "tiny"
        (repo / "README.md").write_text("several studies\n")
    (root / "verdict.md").write_text("# Verdict\n\n## Answer: Q1\n9 LUT.\n")
    (root / "decisions.md").write_text("# Decisions\n")
    git(repo, "init", "-q", "-b", "main")
    commit(repo, "start")
    return repo, root


def sub_path(repo: Path, root: Path, other: Path) -> Path:
    return other / root.relative_to(repo)


# ── the fingerprint ──────────────────────────────────────────────────────────────────


def test_the_dossier_ends_with_its_inputs_fingerprint_and_regenerates_byte_stable(tmp_path):
    _, root = study(tmp_path)
    first = generate(root)
    last = first.decode().rstrip("\n").splitlines()[-1]
    assert last.startswith("<!-- dossier inputs (sha256): ") and last.endswith(" -->")
    assert inputs.read(first.decode()) == inputs.fingerprint(root)
    assert inputs.fingerprint(root)["results/records.jsonl"] == "missing"
    # no hash-looking token of commit length (7 to 40 hex digits) a scan could take for
    # a commit id: the digests are 64 digits and stand after "="
    assert not re.search(r"(?<![0-9A-Za-z])[0-9a-f]{7,40}(?![0-9A-Za-z])", last)
    assert generate(root) == first  # same inputs, same bytes: no time stamp
    assert state(root) == "current" and read(root).dossier_exact


def test_records_appended_after_the_dossier_are_stale_and_named(tmp_path):
    from test_guide import add

    _, root = study(tmp_path)
    generate(root)
    touch(root / "dossier.md", time.time() + 600)  # times would say current
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (1.0, "ns")})
    s = read(root)
    assert s.dossier == "stale" and s.dossier_changed == ["results/records.jsonl"]
    titles = [x.title for x in guide.steps(s)]
    assert any("Regenerate the dossier" in t and "results/records.jsonl" in t for t in titles)
    generate(root)
    assert state(root) == "current"


# ── fresh clones, both directions ────────────────────────────────────────────────────


def test_a_fresh_clone_of_a_finished_study_is_current(tmp_path):
    repo, root = study(tmp_path)
    generate(root)
    commit(repo, "finished")
    c = clone(repo, tmp_path / "clone")
    scramble(c, "dossier.md", "verdict.md", "brief.md")  # dossier checked out first
    assert state(c) == "current"


def test_an_input_committed_after_the_dossier_is_stale_in_a_clone(tmp_path):
    repo, root = study(tmp_path)
    generate(root)
    commit(repo, "dossier")
    (root / "verdict.md").write_text("# Verdict\n\n## Answer: Q1\n10 LUT.\n")
    commit(repo, "verdict changed")
    c = clone(repo, tmp_path / "clone")
    scramble(c, "verdict.md", "dossier.md")  # dossier checked out last
    assert state(c) == "stale" and read(c).dossier_changed == ["verdict.md"]
    assert state(root) == "stale"


# ── the review's cases ───────────────────────────────────────────────────────────────


def test_a_subdirectory_study_regenerated_after_a_committed_input_is_current(tmp_path):
    """F1: a study inside a larger repository, an input change the dossier does not
    render (a decisions.md entry) committed: regenerating must clear "stale"."""
    repo, root = study(tmp_path, sub=True)
    generate(root)
    commit(repo, "dossier")
    (root / "decisions.md").write_text("# Decisions\n\n- 2026-12-02: chose W=8.\n")
    commit(repo, "decision")
    assert state(root) == "stale"
    before = (root / "dossier.md").read_bytes()
    after = generate(root)
    assert after != before  # the fingerprint moved with the input
    assert state(root) == "current"
    commit(repo, "dossier regenerated")
    assert generate(root) == after and state(root) == "current"
    c = clone(repo, tmp_path / "clone")
    assert state(sub_path(repo, root, c)) == "current"


def test_an_edit_committed_together_with_an_older_dossier_is_stale_everywhere(tmp_path):
    """F2: generated, then an input edited, both committed in one commit: stale in the
    author's tree after any touch, and in every clone."""
    repo, root = study(tmp_path)
    generate(root)
    (root / "brief.md").write_text((root / "brief.md").read_text() + "\nOne more line.\n")
    commit(repo, "together")
    scramble(root, "brief.md", "dossier.md")  # a touch, stash or branch round trip
    assert state(root) == "stale"
    c = clone(repo, tmp_path / "clone")
    scramble(c, "brief.md", "dossier.md")
    assert state(c) == "stale" and read(c).dossier_changed == ["brief.md"]


def test_a_shallow_clone_of_a_stale_history_is_stale(tmp_path):
    """F3: ``--depth 1`` (hosted CI checkouts) shows every file as added at the boundary."""
    repo, root = study(tmp_path)
    generate(root)
    commit(repo, "dossier")
    (root / "contract.md").write_text((root / "contract.md").read_text() + "\nReworded.\n")
    commit(repo, "contract reworded")
    c = clone(repo, tmp_path / "shallow", "--depth", "1")
    scramble(c, "contract.md", "dossier.md")
    assert state(c) == "stale"


def test_a_deleted_or_renamed_input_is_stale(tmp_path):
    """F6: an input removed (or renamed away) after the dossier is a change."""
    repo, root = study(tmp_path)
    generate(root)
    commit(repo, "dossier")
    git(repo, "mv", "decisions.md", "decisions-old.md")
    commit(repo, "renamed")
    c = clone(repo, tmp_path / "clone")
    scramble(c, "verdict.md", "dossier.md")
    assert state(c) == "stale" and read(c).dossier_changed == ["decisions.md"]
    assert state(root) == "stale"


# ── a dossier written before fingerprints ────────────────────────────────────────────


def test_a_dossier_without_a_fingerprint_falls_back_to_times_and_says_so(tmp_path):
    _, root = study(tmp_path)
    text = generate(root).decode()
    old = "\n".join(ln for ln in text.splitlines() if not ln.startswith("<!-- dossier "))
    (root / "dossier.md").write_text(old + "\n")
    now = time.time()
    touch(root / "dossier.md", now + 10)
    touch(root / "verdict.md", now)
    s = read(root)
    assert s.dossier == "current" and not s.dossier_exact
    touch(root / "verdict.md", now + 20)
    s = read(root)
    assert s.dossier == "stale" and not s.dossier_exact and s.dossier_changed == []
    step = next(x for x in guide.steps(s) if x.title.startswith("Regenerate the dossier"))
    assert "no readable fingerprint" in step.why and "regenerate it once" in step.why
    assert "not model/config.py" in step.why
    generate(root)
    assert read(root).dossier_exact and state(root) == "current"


def test_without_git_the_fingerprint_decides(tmp_path):
    from test_guide import make_study

    root = make_study(tmp_path, git=False)
    generate(root)
    touch(root / "brief.md", time.time() + 600)  # newer, same content
    assert state(root) == "current"
    (root / "brief.md").write_text("# changed\n")
    touch(root / "dossier.md", time.time() + 900)  # older content, newer time
    assert state(root) == "stale"


# ── line endings, study.toml, older and damaged lines ──────────────────────────────


def test_crlf_copies_of_the_inputs_read_current(tmp_path):
    """A checkout with ``core.autocrlf=true`` writes every text input with CRLF: the
    digests are taken with ``\r\n`` read as ``\n``, the records file's too."""
    from test_guide import add

    repo, root = study(tmp_path)
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (1.0, "ns")})
    generate(root)
    commit(repo, "finished")
    for name in inputs.INPUTS:
        p = root / name
        if p.is_file():
            p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert state(root) == "current"
    c = clone(repo, tmp_path / "crlf", "-c", "core.autocrlf=true")
    assert b"\r\n" in (c / "verdict.md").read_bytes()  # the checkout did convert
    assert state(c) == "current"
    (c / "verdict.md").write_bytes(b"# Verdict\r\n\r\n## Answer: Q1\r\n12 LUT.\r\n")
    assert state(c) == "stale" and read(c).dossier_changed == ["verdict.md"]


def test_a_study_toml_edit_is_stale(tmp_path):
    _, root = study(tmp_path)
    generate(root)
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('name = "tiny"', 'name = "tiny2"'))
    assert state(root) == "stale" and read(root).dossier_changed == ["study.toml"]


def test_an_older_line_without_study_toml_reads_stale_until_regenerated(tmp_path):
    _, root = study(tmp_path)
    text = generate(root).decode()
    older = re.sub(r" study\.toml=[0-9a-f]{64}", "", text)
    assert older != text
    (root / "dossier.md").write_text(older)
    s = read(root)
    assert s.dossier == "stale" and s.dossier_exact and s.dossier_changed == ["study.toml"]
    step = next(x for x in guide.steps(s) if x.title.startswith("Regenerate the dossier"))
    assert "differs from its fingerprint: study.toml" in step.title
    generate(root)
    assert state(root) == "current"


def test_a_damaged_line_falls_back_to_times(tmp_path):
    _, root = study(tmp_path)
    text = generate(root).decode()
    (root / "dossier.md").write_text(text.replace("brief.md=", "notes.md="))
    touch(root / "verdict.md", time.time() + 600)
    s = read(root)
    assert s.dossier == "stale" and not s.dossier_exact
    assert inputs.read(text[: text.rindex(" -->")]) is None  # truncated: unreadable
