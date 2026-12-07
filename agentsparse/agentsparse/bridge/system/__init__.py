"""System checks: a whole kernel's per-step state against an emulator with the same
arithmetic (``docs/system-check.md``).

Execution and checking are kept apart. An executor (the emulator itself, a C simulation,
an RTL simulation, the card, a study's host program) writes a **run directory**
(:mod:`.rundir`); the checker reads run directories and never runs the kernel. The study
declares a **system manifest** (``system.toml``, :mod:`.manifest`): the probes the kernel
exposes per step and layer, the arithmetic class of each, its quantisers and tolerances,
and the emulator, a NumPy class written against :mod:`.emulator`'s protocol.

The modules, one job each:

- :mod:`.manifest`: the manifest's schema and validator;
- :mod:`.rundir`: the run-directory format (``system-run`` 1), writer and reader;
- :mod:`.emulator`: the emulator protocol (``op``, ``Emulator``, taps, overrides);
- :mod:`.faults`: the fault library for negative controls;
- :mod:`.tolerance`: block error and the per-class comparison rules;
- :mod:`.ties`: tie recognition (by tap and by search) and the tie budget;
- :mod:`.teacher`: the teacher-forced driver (one verdict per step and layer);
- :mod:`.controls`: the negative-control runs and the separation line;
- :mod:`.freerun`: the free-running divergence analysis;
- :mod:`.pair`: two run directories compared byte for byte;
- :mod:`.document`: the check document (JSON) and its ``check.md``;
- :mod:`.record`: the record of a check;
- :mod:`.guard`: refusing outputs inside a tool repository;
- :mod:`.check`: one check end to end (what ``asp bridge system check`` runs);
- :mod:`.cli`: ``asp bridge system check|audit``.

NumPy is the only third-party dependency; nothing here imports torch or the injector.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# Lazy: ``asp`` builds its parser by importing ``.cli``; NumPy loads on first use.
_LAZY = {"Emulator": "emulator", "op": "emulator", "load_manifest": "manifest"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        mod = import_module(f".{_LAZY[name]}", __name__)
        value = getattr(mod, "load" if name == "load_manifest" else name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Emulator", "load_manifest", "op"]
