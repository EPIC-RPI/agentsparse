"""Files a study takes from another study, pinned (flow/depends.py, study.toml [[depends]]).

2026-11-27 (found by a lane-group study): its golden arithmetic is the kernel
study's emulator; the framework had no way to name it, so the study vendored copies and
checked them by hand, and its tests read the kernel study's working tree, which changed
under a run while that study's builder edited it. A declared pin is checked against the
copies and the other study's commit (never its working tree), drift is a named gap or a
"re-pin" step, and the golden tests read the pinned snapshot."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from agentsparse.flow import depends

EMU_V1 = "def lin_acc(x):\n    return x + 1\n"
EMU_V2 = "def lin_acc(x):\n    return x + 2\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                           "user.email=t@t", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _other(tmp_path: Path) -> tuple[Path, str]:
    other = tmp_path / "kernel"
    (other / "model").mkdir(parents=True)
    (other / "model" / "emu.py").write_text(EMU_V1)
    _git(other, "init", "-q", "-b", "main")
    _git(other, "add", "-A")
    _git(other, "commit", "-qm", "v1")
    return other, _git(other, "rev-parse", "HEAD")


def _unit(tmp_path: Path, block: str, copy: str | None = EMU_V1) -> Path:
    root = tmp_path / "unit"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "unit"\ntop = "u"\n\n' + block + "\n")
    (root / "model" / "config.py").write_text(
        "PARAMS = {}\n\nfrom agentsparse.flow.params import finalize\n\nfinalize(globals())\n")
    if copy is not None:
        (root / "model" / "vendor_emu.py").write_text(copy)
    (root / "model" / "test_pinned.py").write_text(
        "from agentsparse.flow.depends import pinned\n\n\ndef test_reads_the_pin():\n"
        "    assert 'x + 1' in pinned('kernel', 'model/emu.py').read_text()\n")
    return root


def _block(tmp_path: Path, other: Path, commit: str, copy: bool = True) -> str:
    block = depends.pin_block(tmp_path / "unit", "kernel", "../kernel", commit,
                              ["model/emu.py"])
    if copy:
        block = block.replace('" },', '", copy = "model/vendor_emu.py" },')
    return block


def test_a_pin_is_printed_and_read_back(tmp_path):
    other, c1 = _other(tmp_path)
    (tmp_path / "unit").mkdir()
    block = _block(tmp_path, other, c1)
    (dep,) = depends.declared(tomllib.loads(block))
    assert (dep.name, dep.path, dep.commit) == ("kernel", "../kernel", c1)
    assert dep.files[0].sha256 == depends.digest(EMU_V1.encode())
    assert dep.files[0].copy == "model/vendor_emu.py"
    # pin prints the full commit, even from a short one (2026-11-27: seven digits)
    short = depends.pin_block(tmp_path / "unit", "kernel", "../kernel", c1[:7],
                              ["model/emu.py"])
    assert f'commit = "{c1}"' in short and len(c1) == 40
    with pytest.raises(depends.DependsError, match="needs name and commit"):
        depends.declared({"depends": [{"name": "x"}]})
    with pytest.raises(depends.DependsError, match="no files"):
        depends.declared({"depends": [{"name": "x", "commit": "1234abc"}]})
    for moving in ("HEAD", "main", "12"):  # a pin is a commit hash
        with pytest.raises(depends.DependsError, match="is not a commit hash"):
            depends.declared({"depends": [{"name": "x", "commit": moving,
                                           "files": [{"path": "a", "sha256": "0"}]}]})


def test_the_pin_holds_and_the_other_studys_working_tree_is_never_read(tmp_path):
    other, c1 = _other(tmp_path)
    root = _unit(tmp_path, "")
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + _block(tmp_path, other, c1))
    deps = depends.declared(tomllib.loads((root / "study.toml").read_text()))
    assert [f.kind for f in depends.check(root, deps)] == ["ok"]
    # the other study's builder edits its emulator, uncommitted: nothing changes here
    (other / "model" / "emu.py").write_text("garbage")
    assert [f.kind for f in depends.check(root, deps)] == ["ok"]
    got = depends.export(root, deps, tmp_path / "build")
    assert Path(got["kernel"], "model", "emu.py").read_text() == EMU_V1  # the pinned bytes


def test_a_copy_off_its_pin_a_moved_source_and_a_missing_one(tmp_path):
    other, c1 = _other(tmp_path)
    root = _unit(tmp_path, "", copy=EMU_V2)  # the copy was edited
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + _block(tmp_path, other, c1))
    deps = depends.declared(tomllib.loads((root / "study.toml").read_text()))
    (f,) = depends.check(root, deps)
    assert f.kind == "mismatch" and "vendored copy model/vendor_emu.py differs" in f.text
    (root / "model" / "vendor_emu.py").write_text(EMU_V1)
    (other / "model" / "emu.py").write_text(EMU_V2)
    _git(other, "commit", "-qam", "v2")  # the other study moved on
    (f,) = depends.check(root, deps)
    assert f.kind == "moved" and f"({c1} -> HEAD " in f.text and "re-pin" in f.text
    deps[0].path = "../nowhere"
    (f,) = depends.check(root, deps)
    assert f.kind == "gap" and "not verified" in f.text
    deps[0].path, deps[0].commit = "../kernel", "0000000"
    found = depends.check(root, deps)
    assert found[0].kind == "gap" and "commit 0000000 is not in" in found[0].text


def test_the_golden_step_checks_exports_and_fails_on_a_mismatch(tmp_path):
    from agentsparse import results
    from agentsparse.flow import regress

    other, c1 = _other(tmp_path)
    root = _unit(tmp_path, "")
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + _block(tmp_path, other, c1))
    out = regress.Run(root, through="golden", only=["golden"], record=True, echo=None).run()
    golden = out["steps"][-1]
    assert golden["status"] == "pass", golden  # the test read the pinned snapshot
    assert golden["detail"].endswith(f"; pins kernel@{c1} checked")  # said on its line
    (rec,) = [r for r in results.load(root) if r["tier"] == "model"]
    assert rec["tools"]["depends"] == f"kernel@{c1}"
    (root / "model" / "vendor_emu.py").write_text(EMU_V2)
    out = regress.Run(root, through="golden", only=["golden"], record=True, echo=None).run()
    golden = out["steps"][-1]
    assert golden["status"] == "fail" and golden["detail"].startswith("depends: kernel:")
    assert len([r for r in results.load(root) if r["tier"] == "model"]) == 1  # no record


def test_asp_next_asks_to_re_pin_when_the_other_study_moved(tmp_path):
    from test_guide import make_study

    from agentsparse import guide

    other, c1 = _other(tmp_path)
    root = make_study(tmp_path)  # brief, approved contract, hardware: asp next goes on
    block = depends.pin_block(root, "kernel", "../kernel", c1, ["model/emu.py"])
    (root / "study.toml").write_text((root / "study.toml").read_text() + "\n" + block + "\n")
    (other / "model" / "emu.py").write_text(EMU_V2)
    _git(other, "commit", "-qam", "v2")
    state = guide.read(root, lint=False)
    titles = [s.title for s in guide.steps(state)]
    assert "Re-pin kernel: the other study moved since the pin" in titles


def test_pinned_names_the_exported_directory(tmp_path, monkeypatch):
    monkeypatch.setenv(depends.ENV, json.dumps({"kernel": str(tmp_path)}))
    assert depends.pinned("kernel", "model/emu.py") == tmp_path / "model" / "emu.py"
    with pytest.raises(LookupError, match="not exported"):
        depends.pinned("other")


def test_the_pins_read_as_one_provenance_line_each(tmp_path):
    """Found 2026-11-27: the pins appeared in no report. The dossier's header and the
    design browser's footer carry one line per pin: name, path, commit (12 digits at
    least), files, and its state."""
    other, c1 = _other(tmp_path)
    root = _unit(tmp_path, "")
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + _block(tmp_path, other, c1))
    raw = tomllib.loads((root / "study.toml").read_text())
    assert depends.summary(root, raw) == [f"kernel (../kernel) at {c1[:12]}, 1 file(s): "
                                          "checked"]
    (root / "model" / "vendor_emu.py").write_text(EMU_V2)
    (line,) = depends.summary(root, raw)
    assert "MISMATCH: kernel: vendored copy model/vendor_emu.py differs" in line
    assert depends.summary(root, {}) == []
    from agentsparse.browser import page
    from agentsparse.browser.build import Site

    site = Site(title="u", subtitle="", root=root, top="u", point={}, overrides={},
                modules={}, order=[], tree=[], reading=[], designs=[], pins=[line])
    assert "Pinned from other studies: kernel (../kernel)" in page.footer(site)


def test_the_dossier_header_names_the_pins(tmp_path):
    from test_guide import make_study

    import agentsparse.dossier as dossier
    from agentsparse.dossier.doc import markdown

    other, c1 = _other(tmp_path)
    root = make_study(tmp_path)
    block = depends.pin_block(root, "kernel", "../kernel", c1, ["model/emu.py"])
    (root / "study.toml").write_text((root / "study.toml").read_text() + "\n" + block + "\n")
    page_one = markdown(dossier.build(root, lint=False).brief)
    assert (f"**Pinned from other studies** (`[[depends]]`): kernel (../kernel) at {c1[:12]}, "
            "1 file(s): checked.") in page_one
