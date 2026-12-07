"""T0 estimators: analytical cost models registered with :mod:`agentsparse.estimate`.

Importing this package registers every model in it. Each module documents the measured
sources its constants come from; every result is tagged ``estimated: True`` by the registry
(AGENTS.md rule 5).
"""

from . import hbm_pricing  # noqa: F401  (registers "hbm_pricing")

__all__ = ["hbm_pricing"]
