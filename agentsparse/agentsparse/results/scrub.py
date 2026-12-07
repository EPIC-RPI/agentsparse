"""What an export or an audit pack takes out of records already written (results.md,
"Export"): host paths, host names and login, and the names of other studies.

Records made before the host-path rule, and producers that name the studies of a kernel
(``tools.study_commit:<name>``, ``tools.unit_study``), carry the machine's home and data
directories, its host names and the names of other studies, private ones included.
:func:`scrubber` returns a function that rewrites every string of a record (keys of
``tools`` too) in two halves:

- **paths and hosts** (:func:`neutral_text`, one function: ``records.neutral_text``, the
  forms ``record()`` writes, results.md "Host paths"): an absolute path inside the study
  root becomes relative to it (the root itself ``.``), under the home directory ``~/...``;
  the machine's host names, and any other host of its domain, become ``<host>``; the login
  name, wherever it is a word (a path component, ``file:///data/x``, a URL's path, free
  text, ``<login>_tmp``), becomes ``<user>``;
- **other studies' names**: each becomes ``other-study-<n>`` (numbered in order of first
  appearance within one export), case-insensitively. A name with a separator or a digit
  in it (``private-x``, ``kv-sink``) is distinctive and is replaced wherever it occurs,
  glued to other text too (``private-x_v2``, ``cases-private-x``); a plain word (``build``)
  only as a path component under ``cases/``, so a study named like a common directory or
  word rewrites neither ``build/...`` paths nor prose. The study's own names (glued too:
  ``kv-sink-large_v2``) are never replaced. A URL's path is left as it is, but for the
  login in it. Another study is any study directory beside this one, any
  ``cases/<name>`` a path names, a ``tools.study_commit:<name>`` key and the last part of
  ``tools.unit_study``: names of studies the records point at, not names in general.
"""

from __future__ import annotations

import getpass
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

Row = dict[str, Any]

_CASES = re.compile(r"(?:^|/)cases/([A-Za-z0-9][A-Za-z0-9_.-]*)")
STUDY_COMMIT = "study_commit:"
OTHER = "other-study-"
USER_MARK = "<user>"


def _login() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return ""


def neutral_text(text: str, root: Path | None) -> str:
    """``text`` with its absolute paths, login and host names in the neutral forms of the
    module docstring (paths and hosts: ONE function): ``records.neutral_text`` (results.md,
    "Host paths": what ``record()`` writes since 2026-11-24), plus the login wherever it is
    a word (free text, ``<login>_tmp``, a URL's path), which a record may still hold."""
    return _neutral(root)(text)


def _neutral(root: Path | None) -> Callable[[str], str]:
    from . import records

    neutral = records._Neutral(root)  # built once per export (records.neutral_text's)
    user = _login()
    user_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])") \
        if len(user) >= 2 else None

    def text(s: str) -> str:
        out = neutral.text(s)
        return user_re.sub(USER_MARK, out) if user_re is not None else out

    return text


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _strings(v)


def other_studies(rows: Iterable[Row], root: Path | None, own: Iterable[str]) -> list[str]:
    """Names of the studies other than this one (``own``: its name and directory name)
    that ``rows`` point at, and the study directories beside ``root``."""
    mine = {o.lower() for o in own if o}
    found: list[str] = []

    def add(name: str) -> None:
        name = name.strip().strip("/")
        if name and name.lower() not in mine and name.lower() not in \
                {f.lower() for f in found} and len(name) >= 3:
            found.append(name)

    if root is not None:
        parent = Path(root).resolve().parent
        try:
            for d in sorted(parent.iterdir()):
                if d.is_dir() and (d / "study.toml").is_file():
                    add(d.name)
        except OSError:
            pass
    for r in rows:
        tools = r.get("tools") or {}
        for k, v in tools.items():
            if str(k).startswith(STUDY_COMMIT):
                add(str(k)[len(STUDY_COMMIT):])
            if k == "unit_study" and isinstance(v, str):
                add(Path(v.rstrip("/")).name)
        for s in _strings(r):
            for m in _CASES.finditer(s):
                add(m.group(1))
    return found


def _distinctive(name: str) -> bool:
    """A name with a separator or a digit: replaced wherever it occurs."""
    return bool(re.search(r"[^A-Za-z]", name))


def scrubber(rows: Iterable[Row], root: Path | None, own: Iterable[str] = ()
             ) -> Callable[[Any], Any]:
    """The rewrite of the module docstring for the records ``rows`` of the study at
    ``root`` (``own``: the names that are this study's)."""
    rows = list(rows)
    own = [o for o in own if o]
    names = other_studies(rows, root, own)
    label = {n.lower(): f"{OTHER}{i}" for i, n in enumerate(names, 1)}
    glued = sorted((n for n in names if _distinctive(n)), key=len, reverse=True)
    plain = sorted((n for n in names if not _distinctive(n)), key=len, reverse=True)
    parts = [re.escape(n) for n in glued]
    # a plain word (``build``, ``model``): only as a path component under cases/; in free
    # text it is a word, not a name
    parts += [rf"(?<=cases/){re.escape(n)}(?![\w.-])" for n in plain]
    name_re = re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE) if parts \
        else None
    # the study's own names, masked before the others are replaced: a distinctive one
    # wherever it starts a word (``kv-sink-large_v2`` keeps ``kv-sink-large``), a
    # plain one as a whole token
    own_re = re.compile("|".join(
        rf"(?<![\w-]){re.escape(o)}" + ("" if _distinctive(o) else r"(?![\w-])")
        for o in sorted(own, key=len, reverse=True)), re.IGNORECASE) if own else None
    neutral = _neutral(root)

    def names_out(s: str) -> str:
        if name_re is None:
            return s
        kept: list[str] = []
        if own_re is not None:  # the study's own names are masked, never rewritten
            s = own_re.sub(lambda m: kept.append(m.group(0)) or f"\x00{len(kept) - 1}\x00", s)
        s = name_re.sub(lambda m: label.get(m.group(0).lower(), OTHER + "?"), s)
        return re.sub("\x00([0-9]+)\x00", lambda m: kept[int(m.group(1))], s)

    def text(s: str) -> str:
        return names_out(neutral(s))

    def scrub(obj: Any) -> Any:
        if isinstance(obj, str):
            return text(obj)
        if isinstance(obj, dict):
            return {text(str(k)): scrub(v) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return [scrub(v) for v in obj]
        return obj

    return scrub
