"""``asp doc``: the design checked against its prose, and the hand-offs to standard viewers.

The core of ``asp doc`` lives here and needs nothing but yosys: the elaboration
(:mod:`.elab`), the reference resolver of the walkthrough (:mod:`.refs`), the header
interface check (:mod:`.interfaces`), ``asp doc --check`` (:mod:`.check`), the exports for
Surfer, GTKWave and netlistsvg (:mod:`.export`) and the VCD reader (:mod:`.vcd`). The
design browser (the HTML page, its diagrams, logic views, waveforms and guided tour) is a
separate, optional package, ``agentsparse.browser``, that these entry points load when it
is installed.

```python
from agentsparse import hwdoc
report = hwdoc.check_study(root)              # problems: prose, sections, Interfaces names
hwdoc.browser_available()                     # the page can be written
site = hwdoc.build_study(root, overrides={"K": 32})   # the browser's site (BrowserAbsent)
html = hwdoc.render(site)
hwdoc.write_study(root, "design.html")
```

Dependency direction: ``hwdoc`` imports ``agentsparse.browser`` only inside these
functions; the browser imports ``hwdoc`` (and the rest of the core) freely. See
docs/hwdoc.md for what is derived and what is authored.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .check import Report
from .inputs import BrowserAbsent, DocError, Inputs, NoHardware, ToolAbsent, study_inputs

__all__ = ["BrowserAbsent", "DocError", "Inputs", "NoHardware", "Report", "Site",
           "ToolAbsent", "browser_available", "build", "build_study", "check_study",
           "export_site", "render", "study_inputs", "write_study"]

BROWSER = "agentsparse.browser"


def browser_available() -> bool:
    """The design browser (``agentsparse.browser``) can be imported."""
    try:
        return importlib.util.find_spec(BROWSER) is not None
    except (ImportError, ValueError):
        return False


def _browser() -> Any:
    if not browser_available():
        raise BrowserAbsent("the design browser (agentsparse.browser) is not installed; "
                            "`asp doc --check` and the exports work without it")
    return importlib.import_module(BROWSER)


def __getattr__(name: str) -> Any:  # hwdoc.Site, hwdoc.build, hwdoc.render: the browser's
    if name in ("Site", "build", "render"):
        return getattr(_browser(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_study(root: str | Path, overrides: dict[str, Any] | None = None, *,
                public: bool = False, harness_cell: str | None = None,
                engine: str = "auto", out: Path | None = None, waves: bool = False,
                check_stale: bool = True, keep_vcd_mb: int | None = None) -> Any:
    """The browser's site of the study at ``root`` (raises :class:`BrowserAbsent`)."""
    browser = _browser()
    inp = study_inputs(Path(root), dict(overrides or {}), harness_cell=harness_cell)
    inp.public, inp.engine, inp.out, inp.check_stale = public, engine, out, check_stale
    inp.waves, inp.keep_vcd_mb = waves, keep_vcd_mb
    site = browser.build(inp)
    if waves:
        browser.attach_waves(site, inp)
    return site


def check_inputs(inp: Inputs, *, waves: bool = False, browser: bool | None = None) -> Any:
    """``asp doc --check`` of ``inp``: the core check (:mod:`.check`: prose references,
    walkthrough sections, ``Interfaces:`` names; it elaborates, never synthesizes), unless
    the browser's build is needed: ``browser=True``, a guided tour (``tour.toml``: its
    claims are checked on the browser's logic views), ``waves`` (the traces) or an HLS
    study (the stage check). ``browser=False`` forces the core check (the tour is then
    not checked, and said)."""
    from . import check, inputs

    st, _ = inputs.privacy(inp)
    tour = inp.root is not None and (inp.root / "tour.toml").is_file()
    hls = st is not None and st.flavor == "hls"
    if browser is None:
        browser = bool(waves or tour or hls)
    if browser or waves or hls:
        if not browser_available():
            if hls:
                raise BrowserAbsent("the HLS stage check reads the design browser's page "
                                    "builder, which is not installed")
            if waves:
                raise BrowserAbsent("--waves needs the design browser (agentsparse.browser)")
            if browser and not tour:
                raise BrowserAbsent("the design browser (agentsparse.browser) is not "
                                    "installed")
        else:
            b = _browser()
            site = b.build(inp)
            if waves:
                b.attach_waves(site, inp)
            return site
    rep = check.check(inp)
    if tour and browser_available():
        rep.notes = [n for n in rep.notes if not n.startswith("tour.toml")]
        rep.notes.append("tour.toml not checked (--core): its claims need the design "
                         "browser's logic views; asp doc --check without --core checks them")
    return rep


def check_study(root: str | Path, overrides: dict[str, Any] | None = None, *,
                public: bool = False, harness_cell: str | None = None,
                waves: bool = False, check_stale: bool = False,
                browser: bool | None = None) -> Any:
    """The problems ``asp doc --check`` reports for the study at ``root``; the result has
    ``problems``, ``modules`` and ``notes`` (a browser site, or a :class:`Report`)."""
    inp = study_inputs(Path(root), dict(overrides or {}), harness_cell=harness_cell)
    inp.public, inp.check_stale, inp.waves = public, check_stale, waves
    return check_inputs(inp, waves=waves, browser=browser)


def export_site(site: Any, page: str | Path, export_dir: str | Path | None = None, *,
                schematics: bool = True) -> Any:
    """Write the standard-viewer exports (docs/hwdoc.md, ``export``) and point the page at
    them: ``build/hwdoc/export/`` by default. ``site`` is the browser's site or the core
    check's :class:`Report` (netlists and schematics; waveforms come with the browser)."""
    import os

    from . import export

    page = Path(page)
    root = Path(export_dir) if export_dir else (getattr(site, "work", None)
                                                or page.parent / "build" / "hwdoc") / "export"
    site.export = export.write(site, root.resolve(), schematics=schematics)
    site.page_dir = page.resolve().parent
    site.export_rel = os.path.relpath(root.resolve(), page.resolve().parent).replace(
        os.sep, "/")
    return site.export


def write_study(root: str | Path, out: str | Path = "design.html", **kw: Any) -> Path:
    root = Path(root)
    path = Path(out) if Path(out).is_absolute() else root / out
    site = build_study(root, out=path, **kw)
    export_site(site, path)
    path.write_text(_browser().render(site))
    return path
