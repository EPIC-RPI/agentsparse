"""The study's operating procedure and skills, served by the installed package.

``asp new`` used to copy ``AGENTS.md`` and ``.claude/skills/`` into every study, and every
copy drifted from the template. The text now lives here (``guide/skilldata/``): a study
holds ``AGENTS.md`` (the procedure, which an agent reads at the start of every session, so
it stays a file) and, under ``.claude/skills/<name>/SKILL.md``, a pointer per skill whose
body says to run ``asp skill show <name>``. Any agent reads a skill the same way, from the
neutral command, whatever loads skills from ``.claude/``.

``asp skill list`` / ``show NAME [FILE]`` / ``path NAME`` read the package;
``asp skill sync`` rewrites a study's ``AGENTS.md`` and skill pointers from it and removes
pointers to skills the package no longer has; :func:`drift` (``asp check``) names every
difference ``asp skill sync`` would remove.

The study's Claude Code permission rules (``.claude/settings.json``) are the researcher's:
no tool changes an existing study's ``.claude/settings.json`` (its rules are the study's
own; ``asp new`` copies the template's into a new study), and ``asp skill sync`` neither creates nor
changes it. The package holds a reference of the ask and deny rules only
(``skilldata/settings.json``, the template's lists) and :func:`permission_drift` (``asp
skill check``) only reports, per study: a card command the study's rules let run without
asking, an allow rule that can wrap any command (a card command run through it is not
asked), and an ask or deny rule of the reference the study lacks. It never suggests
loosening a rule: the reference has no allow rules.
"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "skilldata"
RULES = "AGENTS.md"
SETTINGS = "settings.json"  # skilldata/settings.json: the reference rules (never copied)
PERMISSION_LISTS = ("allow", "ask", "deny")
# Commands that link a bitstream or run on the card: a study's rules must not let them run
# unasked (AGENTS.md rule 6, the human gates of docs/commands.md).
CARD_COMMANDS = ("asp deploy build", "asp deploy run", "asp xclbin run")
# Commands that run another command line given to them: an allow rule for one of them
# (``Bash(python:*)``, ``Bash(flock:*)``) lets a card command run unasked behind it.
WRAPPERS = ("bash", "sh", "zsh", "dash", "env", "flock", "timeout", "nohup", "nice",
            "xargs", "sudo", "exec", "eval", "time", "srun", "python", "python3")
POINTER_MARK = "asp skill show"
_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


class SkillError(KeyError):
    """No such skill or file in the package."""


@dataclass
class Skill:
    name: str
    description: str
    path: Path  # SKILL.md in the package
    files: list[str]  # other files beside it (idioms.md)


def _front(text: str) -> dict[str, str]:
    m = _FRONT.match(text)
    out: dict[str, str] = {}
    for line in (m.group(1).splitlines() if m else []):
        k, _, v = line.partition(":")
        if v:
            out[k.strip()] = v.strip()
    return out


def skills() -> list[Skill]:
    out = []
    for d in sorted(p for p in DATA.iterdir() if (p / "SKILL.md").is_file()):
        front = _front((d / "SKILL.md").read_text())
        out.append(Skill(d.name, front.get("description", ""), d / "SKILL.md",
                         sorted(f.name for f in d.iterdir()
                                if f.is_file() and f.name != "SKILL.md")))
    return out


def get(name: str) -> Skill:
    for s in skills():
        if s.name == name:
            return s
    raise SkillError(f"no skill {name!r}; `asp skill list` names them: "
                     + ", ".join(s.name for s in skills()))


def text(name: str, file: str | None = None) -> str:
    """A skill's ``SKILL.md`` (or one of its other files)."""
    s = get(name)
    if file is None:
        return s.path.read_text()
    if file not in s.files:
        raise SkillError(f"skill {name!r} has no file {file!r} (it has: "
                         + (", ".join(s.files) or "none") + ")")
    return (s.path.parent / file).read_text()


def rules() -> str:
    """The study's operating procedure (``AGENTS.md``)."""
    return (DATA / RULES).read_text()


def pointer(s: Skill) -> str:
    """The ``.claude/skills/<name>/SKILL.md`` a study holds: the front matter that lets an
    agent find the skill, and the command that prints it."""
    more = "".join(f"\n`asp skill show {s.name} {f}` prints {f} beside it." for f in s.files)
    return (f"---\nname: {s.name}\ndescription: {s.description}\n---\n\n"
            f"# {s.name}\n\nThis skill is served by the installed agentsparse package, so "
            f"every study\nreads the current text. Read it now and follow it:\n\n"
            f"```bash\n{POINTER_MARK} {s.name}\n```\n\n"
            f"(`asp skill path {s.name}` prints the file, to open it directly.){more}\n")


def _is_pointer(path: Path, name: str) -> bool:
    return f"{POINTER_MARK} {name}" in path.read_text(errors="replace")


def drift(root: str | Path) -> list[str]:
    """What in the study at ``root`` differs from the package: ``AGENTS.md`` changed or
    missing; a skill copied in full, or a pointer that is not the package's pointer (its
    description, what a skill loader matches on, or its side files changed), a skill of
    the package the study lacks, a pointer to a skill the package no longer has. Empty
    when in step: exactly when :func:`sync` has nothing to write."""
    root = Path(root)
    out = []
    agents = root / RULES
    if not agents.is_file():
        out.append(f"{RULES} is missing (`asp skill sync` writes it)")
    elif agents.read_text() != rules():
        out.append(f"{RULES} differs from the package's (`asp skill sync` refreshes it; "
                   "study-specific notes belong in decisions.md or the brief)")
    base = root / ".claude" / "skills"
    have = {p.parent.name for p in base.glob("*/SKILL.md")} if base.is_dir() else set()
    for s in skills():
        mine = base / s.name / "SKILL.md"
        if s.name not in have:
            out.append(f"skill {s.name} is missing from .claude/skills/")
        elif mine.read_text() != pointer(s):
            out.append(f"skill {s.name}: .claude/skills/{s.name}/SKILL.md "
                       + ("is an older pointer (description or side files differ from the "
                          "package's)" if _is_pointer(mine, s.name) else
                          "is an old copy that differs from the package's")
                       + " (`asp skill sync` rewrites it)")
        else:
            stray = [f for f in s.files if (base / s.name / f).is_file()]
            if stray:
                out.append(f"skill {s.name}: old copies beside the pointer: "
                           + ", ".join(stray) + " (`asp skill sync` removes them)")
    for name in sorted(_obsolete(base, have)):
        out.append(f"skill {name} points to the package, which has no such skill "
                   "(`asp skill sync` removes the pointer)")
    return out


def _obsolete(base: Path, have: set[str]) -> list[str]:
    """Pointers to skills the package no longer has (a study's own skill is kept)."""
    return sorted(n for n in have - {s.name for s in skills()}
                  if _is_pointer(base / n / "SKILL.md", n))


def sync(root: str | Path) -> list[Path]:
    """Write the package's ``AGENTS.md`` and a pointer per skill into the study at
    ``root`` (a full copy of a package skill, and its side files, are replaced by the
    pointer) and remove pointers to skills the package no longer has. Returns the files
    written or removed."""
    root = Path(root)
    changed = []
    agents = root / RULES
    if not agents.is_file() or agents.read_text() != rules():
        agents.write_text(rules())
        changed.append(agents)
    for s in skills():
        d = root / ".claude" / "skills" / s.name
        d.mkdir(parents=True, exist_ok=True)
        want = pointer(s)
        p = d / "SKILL.md"
        if not p.is_file() or p.read_text() != want:
            p.write_text(want)
            changed.append(p)
        for f in s.files:
            if (d / f).is_file():
                (d / f).unlink()
                changed.append(d / f)
    base = root / ".claude" / "skills"
    for name in _obsolete(base, {p.parent.name for p in base.glob("*/SKILL.md")}):
        p = base / name / "SKILL.md"
        p.unlink()
        changed.append(p)
        if not any(p.parent.iterdir()):
            p.parent.rmdir()
    return changed


# --- permission rules: reported, never written --------------------------------------------


def settings() -> dict:
    """The package's reference permission rules for a study (``skilldata/settings.json``):
    the ask and deny rules a study should hold; no allow rules (nothing to loosen to)."""
    return json.loads((DATA / SETTINGS).read_text())


def _parse(rule: str) -> tuple[str, str | None]:
    """``Bash(asp x:*)`` -> ``("Bash", "asp x:*")``; a bare ``Bash`` -> ``("Bash", None)``
    (every use of the tool)."""
    m = re.fullmatch(r"\s*([A-Za-z_][\w-]*)\s*(?:\((.*)\))?\s*", rule, re.S)
    if not m:
        return rule, ""
    return m.group(1), m.group(2)


def _reaches(rule: str, tool: str, target: str) -> bool:
    """Whether ``rule`` applies to a use of ``tool`` on ``target`` (a command line for
    Bash, a path for Edit and Write): ``X:*`` is the prefix ``X`` (``X`` itself or ``X``
    and arguments), ``*`` a wildcard, anything else the exact text."""
    name, body = _parse(rule)
    if name != tool:
        return False
    if body is None or body.strip() in ("", "*", ":*"):
        return True
    if body.endswith(":*"):
        prefix = body[:-2]
        return target == prefix or target.startswith(prefix + " ")
    if "*" in body:
        return fnmatch.fnmatchcase(target, body.replace("**", "*")) or \
            target == body.rstrip(" *")
    return target == body


def _probes(rule: str) -> tuple[str, list[str]]:
    """The tool and the uses a reference rule stands for: its command with and without
    arguments, or its path."""
    name, body = _parse(rule)
    body = body or ""
    if name == "Bash" and body.endswith(":*"):
        cmd = body[:-2]
        return name, [cmd, f"{cmd} ARGS"]
    return name, [body.replace("**", "x/y")] if "*" in body else [body]


def _held(perms: dict, rule: str, lists: tuple[str, ...]) -> bool:
    """Whether the study's ``lists`` (ask and deny, or deny) hold ``rule`` or rules that
    cover every use it stands for."""
    mine = [r for n in lists for r in perms.get(n, [])]
    if rule in mine:
        return True
    tool, uses = _probes(rule)
    return all(any(_reaches(r, tool, u) for r in mine) for u in uses)


def _settings_state(root: Path) -> tuple[dict | None, str]:
    """The study's permissions table and ``""``, or ``None`` and why it cannot be read."""
    path = root / ".claude" / SETTINGS
    if not path.is_file():
        return None, "missing"
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        return None, f"is not JSON ({exc})"
    perms = data.get("permissions", {}) if isinstance(data, dict) else None
    if not isinstance(perms, dict):
        return None, "has no permissions table"
    for name in PERMISSION_LISTS:
        rules = perms.get(name, [])
        if not isinstance(rules, list) or not all(isinstance(r, str) for r in rules):
            return None, f"permissions.{name} is not a list of rules"
    return perms, ""


def wraps_any_command(rule: str) -> bool:
    """Whether an allow rule lets a command run another command line unasked: all of Bash,
    a wrapper (:data:`WRAPPERS`, by its program's base name: ``Bash(/x/bin/python3:*)``
    too) with any arguments, or ``asp`` / ``asp slots`` with any arguments (``asp slots run
    -- CMD``)."""
    name, body = _parse(rule)
    if name != "Bash":
        return False
    body = (body or "").strip()
    if body in ("", "*", ":*"):
        return True
    if body.endswith(":*"):
        prefix = body[:-2]
    elif body.endswith("*"):
        prefix = body.rstrip("* ")
    else:
        return False  # an exact command line runs only itself
    words = prefix.split()
    if not words:
        return True
    prog = words[0].rsplit("/", 1)[-1]
    wrapper = prog in WRAPPERS or re.fullmatch(r"python3(\.\d+)?", prog) is not None
    return (wrapper and len(words) == 1) or words in (["asp"], ["asp", "slots"])


def permission_drift(root: str | Path) -> list[str]:
    """What the study's ``.claude/settings.json`` lacks against the package's reference
    rules, as report lines (nothing is written; module docs): a card command
    (:data:`CARD_COMMANDS`) an allow rule lets run with no ask or deny rule over it, an
    allow rule that can wrap any command (:func:`wraps_any_command`), and the reference's
    ask and deny rules the study does not hold (in ask or deny for an ask rule, in deny for
    a deny rule; a broader rule of the study that covers one holds it). A missing file
    names the reference's rules; an unreadable one is one line."""
    root = Path(root)
    where = f".claude/{SETTINGS}"
    want = settings()["permissions"]
    perms, why = _settings_state(root)
    if perms is None:
        if why == "missing":
            return [f"{where} is missing: it lacks the reference's ask rule(s) "
                    + ", ".join(want.get("ask", [])) + " and deny rule(s) "
                    + ", ".join(want.get("deny", [])) + " (the researcher's to add)"]
        return [f"{where} {why}: its permission rules cannot be read (fix it by hand)"]
    out = []
    for r in perms.get("allow", []):
        if wraps_any_command(r):
            out.append(f"{where}: an allow rule that can wrap any command: {r} (a card "
                       "command run through it is not asked)")
    for cmd in CARD_COMMANDS:
        uses = [cmd, f"{cmd} ARGS", cmd.replace("asp ", "asp -C DIR ", 1)]
        for use in uses:
            gated = any(_reaches(r, "Bash", use) for n in ("ask", "deny")
                        for r in perms.get(n, []))
            allowed = [r for r in perms.get("allow", []) if _reaches(r, "Bash", use)]
            if allowed and not gated:
                out.append(f"{where}: card command `{cmd}` runs without asking (`{use}` is "
                           f"allowed by {allowed[0]} and no ask or deny rule covers it)")
                break
    for name, lists in (("ask", ("ask", "deny")), ("deny", ("deny",))):
        lacks = [r for r in want.get(name, []) if not _held(perms, r, lists)]
        if lacks:
            out.append(f"{where}: lacks the reference's {name} rule(s) " + ", ".join(lacks))
    return out
