"""The fingerprint of a dossier's inputs: what ``asp next`` compares to say whether
``dossier.md`` is current.

``asp dossier`` ends ``dossier.md`` with one HTML comment (hidden where Markdown is
rendered) holding the sha256 of each input as found when the run started, ``missing`` for
an input that does not exist::

    <!-- dossier inputs (sha256): results/records.jsonl=<64 hex> verdict.md=<64 hex>
         brief.md=<64 hex> contract.md=<64 hex> decisions.md=missing study.toml=<64 hex> -->

(on one line). Line endings are normalised before hashing (``\\r\\n`` read as ``\\n``, the
records file too), so a checkout with ``core.autocrlf`` reads the same digests. The
comparison reads file contents only: it is exact over the inputs it lists in a fresh
clone, a shallow clone and a study inside a larger repository, where file times are
checkout times, and it needs no git. What the dossier also reads but the fingerprint does
not cover: ``model/config.py`` (parameter defaults), the module headers, the sources and,
at a repository-root study, the source commit it names. The same inputs give the same
line, so a regenerated dossier whose inputs did not change is byte-identical.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from agentsparse.results.records import RECORDS_FILE

# The files whose change makes a dossier stale (relative to the study root).
INPUTS = (RECORDS_FILE.as_posix(), "verdict.md", "brief.md", "contract.md", "decisions.md",
          "study.toml")
MISSING = "missing"
_PREFIX = "<!-- dossier inputs (sha256): "
_LINE = re.compile(r"^<!-- dossier inputs \(sha256\): (.*) -->[ \t]*$", re.M)


def digest(path: Path) -> str:
    """sha256 of ``path``'s bytes with ``\\r\\n`` read as ``\\n``, or ``missing``."""
    if not path.is_file():
        return MISSING
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint(root: str | Path) -> dict[str, str]:
    """``{input: sha256 hex or "missing"}`` for the study at ``root``, in :data:`INPUTS`
    order."""
    return {name: digest(Path(root) / name) for name in INPUTS}


def line(prints: dict[str, str]) -> str:
    """The comment ``asp dossier`` writes as the last line of ``dossier.md``."""
    return _PREFIX + " ".join(f"{k}={v}" for k, v in prints.items()) + " -->"


def read(text: str) -> dict[str, str] | None:
    """The fingerprint a dossier's text carries (its last such line), or ``None`` when it
    carries no readable one (written before fingerprints, or damaged: a name that is not
    an input, an item without ``=``). A line written before an input joined
    :data:`INPUTS` lacks that name; :func:`changed` counts it as changed."""
    found = _LINE.findall(text.replace("\r\n", "\n"))
    if not found:
        return None
    out: dict[str, str] = {}
    for item in found[-1].split():
        name, sep, value = item.rpartition("=")
        if not sep or name not in INPUTS:
            return None
        out[name] = value
    return out or None


def changed(root: str | Path, dossier: str | Path) -> list[str] | None:
    """The inputs that differ from the fingerprint ``dossier`` carries, or that it does not
    list (an older line: then the dossier is stale until regenerated); empty: current.
    ``None`` when it carries no readable fingerprint."""
    try:
        then = read(Path(dossier).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    if then is None:
        return None
    now = fingerprint(root)
    return [name for name in INPUTS if then.get(name) != now[name]]
