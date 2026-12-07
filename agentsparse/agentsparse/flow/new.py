"""``asp new``: create a study from the template skeleton.

The template checkout (``--template``, else the site config key ``template``, else the
checkout beside the framework's, :func:`beside`) carries a
``template.toml`` saying what is template-only (dropped), what belongs to each flavor
(the other flavor's files are dropped), which files are renamed, and the top of each
flavor's worked example. The copy holds only what is unique to a study: the regression
driver, parsers, compatibility header and Tcl stay in the package and are called by path.
"""

from __future__ import annotations

import re
import shutil
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

from agentsparse import __version__
from agentsparse.hwtools.site import load_site

MANIFEST = "template.toml"
ALWAYS_IGNORED = (".git", "build", "results", "__pycache__", "sim_build", ".pytest_cache",
                  "*.pyc", "*.jou", "vivado*.log")


class NewError(ValueError):
    """The template or the target directory is not usable."""


BESIDE = "agentsparse-hw-template"  # the template checkout's name beside the framework's


def beside() -> Path:
    """Where a template checkout beside this framework's sits: ``agentsparse-hw-template``
    next to the agentsparse checkout (two repositories cloned side by side, or one
    repository holding both as top-level directories). ``asp check`` looks there too."""
    return Path(__file__).resolve().parents[2].parent / BESIDE


def template_source(explicit: str | Path | None) -> tuple[Path, str]:
    """The template checkout and where it was found: ``--template``, else the site
    config's ``template``, else the checkout beside the framework (:func:`beside`)."""
    site = load_site().get("template")
    if explicit:
        path, how = explicit, "--template"
    elif site:
        path, how = site, "the site config's template"
    elif (beside() / MANIFEST).is_file():
        path, how = beside(), "the checkout beside the framework"
    else:
        raise NewError("no template: the study template, agentsparse-hw-template (its rtl "
                       "and hls skeletons, AGENTS.md, skills), is not beside the framework "
                       f"({beside()}): put it there, or pass --template DIR or set "
                       "'template' in the site config (docs/site-setup.md)")
    path = Path(path).expanduser().resolve()
    if not (path / MANIFEST).is_file():
        raise NewError(f"{path} has no {MANIFEST} (not a template checkout of this flow)")
    return path, how


def template_dir(explicit: str | Path | None) -> Path:
    return template_source(explicit)[0]


def _git(cwd: Path, *args: str) -> str | None:
    from agentsparse.hwtools import launch

    proc = launch.git(args, cwd=cwd, timeout=60)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _other_choices(comment: str, old: str | None, new: str) -> str:
    """A ``# or "x"`` comment listing the alternatives to a value, rewritten for ``new``:
    the old value becomes an alternative and ``new`` stops being one (``visibility =
    "private"  # or "open"``). Any other comment is kept as it is."""
    m = re.match(r"(\s*#\s*or\s+)(.*)$", comment)
    if not m or old is None:
        return comment
    choices = re.findall(r'"([^"]*)"', m.group(2))
    if not choices:
        return comment
    others = [c for c in dict.fromkeys([old, *choices]) if c != new]
    return m.group(1) + ", ".join(f'"{c}"' for c in others) if others else ""


def set_toml_value(text: str, section: str, key: str, value: str) -> str:
    """Replace ``key = ...`` inside ``[section]`` of a study.toml, keeping comments (a
    ``# or "..."`` comment of alternatives is rewritten to name the other choices)."""
    out, current, done = [], None, False
    for line in text.splitlines(keepends=True):
        m = re.match(r"\s*\[([^\]]+)\]", line)
        if m:
            current = m.group(1).strip()
        elif current == section and not done and re.match(rf"\s*{re.escape(key)}\s*=", line):
            comment = re.search(r"\s+#.*$", line.rstrip("\n"))
            pad = re.match(rf"(\s*{re.escape(key)}\s*=\s*)", line)
            assert pad is not None
            old = re.match(rf'\s*{re.escape(key)}\s*=\s*"([^"]*)"', line)
            note = _other_choices(comment.group(0), old.group(1) if old else None, value) \
                if comment else ""
            head = f'{pad.group(1)}"{value}"'
            if note:  # the comment keeps its column (at least one space after the value)
                assert comment is not None
                column = comment.start() + len(comment.group(0)) - len(
                    comment.group(0).lstrip())
                note = " " * max(1, column - len(head)) + note.lstrip()
            line = head + note + "\n"
            done = True
        out.append(line)
    if not done:
        raise NewError(f"template study.toml has no {key} in [{section}]")
    return "".join(out)


def create(target: str | Path, *, flavor: str, harness: str = "none", name: str | None = None,
           visibility: str = "open", template: str | Path | None = None,
           git: bool = True) -> dict[str, Any]:
    src, found = template_source(template)
    manifest = tomllib.loads((src / MANIFEST).read_text())
    flavors = manifest.get("flavor", {})
    if flavor not in flavors:
        raise NewError(f"template has no flavor {flavor!r}; it has {sorted(flavors)}")
    dst = Path(target).expanduser().resolve()
    if dst.exists() and any(dst.iterdir()):
        raise NewError(f"{dst} exists and is not empty")
    name = name or dst.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise NewError(f"study name {name!r}: use letters, digits, '-', '_', '.'")
    commit = _git(src, "rev-parse", "--short", "HEAD")
    # the template directory only: in one repository with the framework, an edit elsewhere
    # is not a change of the template
    dirty = bool(_git(src, "status", "--porcelain", "--", "."))

    # A template that is a git checkout is copied as git sees it (tracked files plus
    # untracked ones that are not ignored), so build products and stale ignored files in
    # the template's working tree never reach a new study.
    listed = _git(src, "ls-files", "--cached", "--others", "--exclude-standard")
    if commit and listed:
        for rel in listed.splitlines():
            if any(part in ALWAYS_IGNORED for part in Path(rel).parts) or not (src / rel).is_file():
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
    else:
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ALWAYS_IGNORED),
                        dirs_exist_ok=True)
    fl = flavors[flavor]
    drops = [*manifest.get("template", {}).get("drop", []), *fl.get("drop", []), MANIFEST]
    for rel in drops:
        p = dst / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for old, new in fl.get("rename", {}).items():
        (dst / old).rename(dst / new)

    toml = (dst / "study.toml").read_text()
    for key, value in (("name", name), ("visibility", visibility), ("flavor", flavor),
                       ("top", fl["top"]), ("package", __version__)):
        toml = set_toml_value(toml, "study", key, value)
    toml = set_toml_value(toml, "harness", "name", harness)
    from agentsparse.harness import default_baseline

    baseline = default_baseline(harness)
    if baseline and re.search(r"(?m)^\s*baseline\s*=", toml):
        toml = set_toml_value(toml, "harness", "baseline", baseline)
    (dst / "study.toml").write_text(toml)
    # AGENTS.md and the skill pointers come from the package (guide/skills.py), so a new
    # study starts in step with the package even from an older template checkout
    from agentsparse.guide import skills

    skills.sync(dst)

    # The checkout's directory name, not its path: a study repo must not carry a home path.
    origin = f"`{src.name}` @ {commit or 'no commit'}{' (uncommitted changes)' if dirty else ''}"
    decisions = dst / "decisions.md"
    if decisions.is_file():
        text = decisions.read_text().rstrip("\n")
        decisions.write_text(
            f"{text}\n\n## {date.today().isoformat()}: study created\n\n"
            f"`asp new --flavor {flavor}` from the template at {origin}, package "
            f"{__version__}. The worked example ({fl['top']}) is the starting point; replace "
            "it module by module, golden function first.\n")
    if git and _git(dst, "init", "-q", "-b", "main") is not None:
        _git(dst, "add", "-A")
        _git(dst, "commit", "-q", "-m", f"Study {name} created by asp new ({flavor}) from "
             f"template {commit or 'uncommitted'}")
    return {"dir": str(dst), "flavor": flavor, "top": fl["top"], "template": str(src),
            "template_from": found, "template_commit": commit, "template_dirty": dirty}
