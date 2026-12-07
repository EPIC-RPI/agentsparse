"""Landing-spot projection models (``asp project``; scoping document section 4F).

A projection says what measured coefficients imply at a landing spot that cannot be
built, under assumptions it states. Every projection is a ``link: projection``,
``tier: projection``, ``estimated: true`` record that cites the records it consumed.

```python
from agentsparse import project, results
rows = results.load(study_dir)
projs, skipped = project.run("memory_bound_stream", rows,
                             settings={"channel_gbps": 19.2, "channels": 8}, dest=study_dir)
project.compare_tiers(results.load(study_dir), "cycles", "sim_rtl", model="request_pricing")
```

Shipped models: ``memory_bound_stream``, ``end_to_end_share``, ``request_pricing``,
``area_overhead`` (``asp project list``; ``asp project <model> --describe``).

Landing spots (:mod:`.landing`; ``asp project spots``): data descriptions of places a unit
could sit, under ``project/spots/*.toml``. ``request_pricing --spot NAME`` re-prices a
measured request mix there, every ranged coefficient propagated to a band:

```python
project.run("request_pricing", rows, settings={"spot": "nvidia_tma_h100",
                                               "fixed_from": "preamble_cycles"}, dest=study_dir)
project.landing.band(rec, "speedup")                    # Band(low, nominal, high, verdict)
project.landing.checklist_markdown("nvidia_tma_h100")   # harness differences to state
```
"""

from . import landing, models  # noqa: F401  (models registers the shipped models)
from .compare import compare, compare_tiers
from .registry import Input, Model, Output, available, get, register
from .runner import Point, Projection, ProjectionError, cited_ids, parse_settings, points, run
from .tiers import TIER_NAMES, TIER_ORDER, evidence_key, rank

__all__ = [
    "TIER_NAMES",
    "TIER_ORDER",
    "Input",
    "Model",
    "Output",
    "Point",
    "Projection",
    "ProjectionError",
    "available",
    "cited_ids",
    "compare",
    "compare_tiers",
    "evidence_key",
    "get",
    "landing",
    "parse_settings",
    "points",
    "rank",
    "register",
    "run",
]
