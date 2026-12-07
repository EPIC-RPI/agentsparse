"""The feasibility dossier (``asp dossier``; scoping document sections 2 and 4G).

Two generated documents, each a query over the study's records, every number citing the
record it comes from:

- the **brief** (``dossier.md``): about one screen and a half that a paper could carry:
  the study in four lines, the trade-off table of its canonical design points against the
  baseline (:mod:`.tradeoff`, formatted by :mod:`.present`), a plot of the main trade-off,
  the brief's questions answered from the records beside the author's statement, and what
  was not shown;
- the **audit** (``audit.md``): everything behind it, laid out for lookup: per question
  the full evidence, the four links (function, cost, behaviour against a baseline,
  projection) per module and tier, verification, tier fidelity, the walkthrough index,
  assumptions, what was not done, record health, decisions and the complete record list.

```python
from agentsparse import dossier
d = dossier.build(study_dir)                    # Dossier(brief=Doc, audit=Doc, figure=svg)
text = dossier.markdown(d.brief)                # the primary output
page = dossier.html_page(d.audit)               # self-contained HTML rendering
dossier.write(study_dir, "dossier.md", html=True)   # dossier.md, audit.md (+ .html, .svg)
answers = dossier.plan_answers(study_dir)       # question -> Answer (records answering it)
```

``plan_answers`` (and ``evidence.answer`` on rows) is the one rule for "which records answer
this evidence-plan entry": the brief and the audit use it, and so can ``asp next``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import declared, inputs
from .brief import BriefBuilder
from .doc import Doc, html_page, markdown
from .evidence import Answer, answer
from .report import PRIVATE_STAMP, Builder, DossierError

__all__ = ["PRIVATE_STAMP", "Answer", "Doc", "Dossier", "DossierError", "answer", "build",
           "audit_tracked", "companion_paths", "html_page", "markdown", "plan_answers",
           "write"]


@dataclass
class Dossier:
    """The two documents of a study's dossier, and the trade-off plot when it has one."""

    brief: Doc
    audit: Doc
    figure: str | None = None  # SVG markup of the plot (the brief embeds it)


def companion_paths(out: str | Path) -> tuple[Path, Path]:
    """(audit, figure) beside the brief ``out``: ``audit.md`` and ``dossier-tradeoff.svg``
    for ``dossier.md``, ``<stem>-audit.md`` and ``<stem>-tradeoff.svg`` otherwise."""
    out = Path(out)
    audit = out.with_name("audit.md" if out.stem == "dossier" else f"{out.stem}-audit.md")
    return audit, out.with_name(f"{out.stem}-tradeoff.svg")


def plan_answers(root: str | Path) -> dict[int, Answer]:
    """For every question of the brief that the dossier can place, the :class:`Answer`
    (status, chosen group, the latest records at the plan's points) its verdict gives."""
    b = Builder(Path(root), lint=False)
    b.header()
    b.verdict()
    return dict(b.plan_answers)


def build(root: str | Path, *, lint: bool = True, public: bool = False,
          out: str | Path = "dossier.md", include_superseded: bool = False) -> Dossier:
    """The dossier of the study at or above ``root``. ``public`` asserts it is for public
    release and refuses a private study or any private record. ``out`` names the brief, so
    its links to the audit and the figure resolve beside it. Records superseded by a later
    design revision are left out (counted, listed in the appendix) unless
    ``include_superseded``."""
    b = Builder(Path(root), lint=lint, include_superseded=include_superseded)
    if public and b.private:
        raise DossierError(f"study {b.st.name!r} is private (or holds private records); a "
                           "public dossier is refused")
    audit = b.build()
    audit_path, figure_path = companion_paths(out)
    audit.links = {Path(out).name: Path(out).with_suffix(".html").name}
    for blk in audit.blocks:  # the audit's own pointer to the brief
        if hasattr(blk, "text") and "](dossier.md)" in getattr(blk, "text", ""):
            blk.text = blk.text.replace("[dossier.md](dossier.md)",
                                        f"[{Path(out).name}]({Path(out).name})")
    bb = BriefBuilder(b, audit=audit_path.name, figure=figure_path.name)
    brief = bb.build()
    return Dossier(brief, audit, bb.svg)


def write(root: str | Path, out: str | Path, *, html: bool = False, lint: bool = True,
          public: bool = False, include_superseded: bool = False) -> list[Path]:
    """Build the dossier of ``root`` and write the brief ``out`` and the audit beside it
    (Markdown), the trade-off plot as SVG when there is one, and with ``html`` the same
    paths with ``.html``. The brief ends with the fingerprint of its inputs
    (:mod:`.inputs`, taken before they are read), which ``asp next`` compares. Returns the
    files written."""
    from agentsparse import study as study_mod

    out = Path(out)
    prints = inputs.fingerprint(study_mod.find_root(Path(root)))
    d = build(root, lint=lint, public=public, out=out, include_superseded=include_superseded)
    audit_path, figure_path = companion_paths(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = []
    root = Path(root).resolve()
    for path, doc in ((out, d.brief), (audit_path, d.audit)):
        text = declared.scrub_paths(markdown(doc), root)
        if path == out:
            text = text.rstrip("\n") + "\n\n" + inputs.line(prints) + "\n"
        path.write_text(text)
        written.append(path)
    if d.figure:
        figure_path.write_text(d.figure)
        written.append(figure_path)
    elif figure_path.exists():
        figure_path.unlink()  # an earlier plot no longer backed by the records
    if html:
        for path, doc in ((out, d.brief), (audit_path, d.audit)):
            page = path.with_suffix(".html")
            page.write_text(declared.scrub_paths(html_page(doc), root))
            written.append(page)
    return written


def audit_tracked(root: str | Path, audit: str | Path) -> bool:
    """``audit`` is tracked by the study's git repository. The audit is generated, large
    (megabytes on a study with thousands of records) and rebuilt by ``asp dossier``
    whenever it is needed: it stays out of git (the template's ``.gitignore``)."""
    from agentsparse.hwtools import launch

    p = launch.git(["-C", str(root), "ls-files", "--error-unmatch", str(Path(audit).resolve())],
                   timeout=30)
    return bool(p.ran and p.returncode == 0)
