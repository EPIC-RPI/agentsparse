"""The study flow: ``asp check``, ``asp new``, ``asp regress``, ``asp sweep``, ``asp synth``.

A study holds only what is unique to it (contract ``docs/contracts/study.md``); this
subpackage is the shared machinery it calls: parameter mirror and header generation
(:mod:`.params`), the regression driver (:mod:`.regress`), cocotb and Vitis runners
(:mod:`.rtl`, :mod:`.hls`), the testbench throughput helper (:mod:`.tb`), sweeps
(:mod:`.sweep`) and study creation (:mod:`.new`). Shared files (the cocotb Makefile
fragment, the HLS compatibility and testbench headers, the Vitis Tcl) ship under
``data/`` and are referenced by path, never copied into a study.

Importing this package is cheap and has no third-party dependency, because a study's
``model/config.py`` imports :func:`agentsparse.flow.params.finalize` in every golden test
and testbench process.
"""

from __future__ import annotations

from pathlib import Path

DATA = Path(__file__).parent / "data"
