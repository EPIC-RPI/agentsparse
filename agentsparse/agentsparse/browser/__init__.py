"""The design browser: one self-contained HTML page of a design, for a person to read.

An optional part of the package: the core (``agentsparse.hwdoc``: ``asp doc --check``,
the exports for Surfer, GTKWave and netlistsvg) works without it, and nothing outside
``hwdoc``'s entry points imports it. Its interface:

**Takes** (all from the core, ``agentsparse.hwdoc``):

- ``Inputs`` (``hwdoc.inputs``): the sources, top, include directories, the parameter
  point and, in a study, its root (brief, walkthrough, records, ``tour.toml``);
- the elaboration (``hwdoc.check.elaborate``: yosys netlists per design, the header tags
  lint reads), the prose resolution (``hwdoc.check.resolver``, ``hwdoc.refs``);
- with ``waves``, the testbenches run once more with a VCD trace (``hwdoc.vcd`` reads it).

**Produces**:

- ``build(inputs) -> Site``: every module's block diagram, state machines, logic views,
  header tags, source, golden function, testbench, records and prose, the problems found
  (``site.problems``, the same the core check reports, plus the guided tour's claims);
- ``render(site) -> str``: the page (HTML, no external resources);
- ``attach_waves(site, inputs)``: the waveforms and the tour's trace claims.

```python
from agentsparse import browser
from agentsparse.hwdoc import study_inputs
site = browser.build(study_inputs(root, {}))
html = browser.render(site)
```

Developer notes: ``DEVELOPING.md`` beside this file.
"""

from __future__ import annotations

from typing import Any

from .build import ModuleDoc, Site, build
from .page import render

__all__ = ["ModuleDoc", "Site", "attach_waves", "build", "render"]


def attach_waves(site: Site, inp: Any) -> Site:
    """Run the testbenches with a trace and attach the waveforms and the tour's trace
    claims to ``site``."""
    from . import tour, wave

    wave.attach(site, inp)
    tour.finish(site)
    return site
