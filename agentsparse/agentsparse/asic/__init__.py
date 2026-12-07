"""ASAP7 cost numbers for a unit: pre-layout synthesis and OpenROAD post-route.

``synth`` is yosys + ABC + OpenSTA (tier ``synth_asic``, estimated); ``route`` drives
OpenROAD-flow-scripts through detailed route, then signs off timing and power on the
extracted parasitics at each corner (tier ``route_asic``), optionally with switching
activity from a simulation dump. Both take a study directory, a ``Design``, or explicit
sources with ``top=`` and ``include_dirs=``. See docs/asic.md.
"""

from .design import Design, explicit, from_study
from .run import analyze, best_fmax, resolve, route, synth

__all__ = ["Design", "analyze", "best_fmax", "explicit", "from_study", "resolve", "route",
           "synth"]
