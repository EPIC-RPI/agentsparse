"""Public docs and the shipped package carry no number measured inside or beside another
group's design (public docs are about the framework and its use cases).
The phrases are the ones removed; `foreign/runner.py` (states no number)
and `docs/foreign-xclbin.md` (a separate question) are not judged here."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHRASES = ("side project", "369k-LUT", "398k-LUT", "68 tasks", "another group's TAPA",
           "70 instead of 165", "512 of 512 frames", "16.7 k cycles")
SKIP = {ROOT / "agentsparse" / "foreign" / "runner.py", ROOT / "docs" / "foreign-xclbin.md"}


def test_no_removed_phrase_is_back():
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")),
             *sorted((ROOT / "agentsparse").rglob("*.md")),
             *sorted((ROOT / "agentsparse").rglob("*.py"))]
    hits = [f"{p.relative_to(ROOT)}: {ph}" for p in files if p not in SKIP
            for ph in PHRASES if ph in p.read_text(errors="replace")]
    assert hits == []
