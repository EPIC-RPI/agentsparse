"""``asp export``: a unit's hardware for somebody else's flow (docs/export.md).

    from agentsparse import export
    m = export.export_rtl("op_spa", "out/op_spa_rtl", root="path/to/study")
    m = export.export_cmodel("op_spa", "out/op_spa_cmodel", root=..., example=True)

- :func:`export_rtl` (``asp export rtl UNIT --out DIR``): the RTL closure as Verilator
  reads it, flat, in compile order, with its headers (or inlined), the licences of the
  vendored files, a manifest with sha256 per file and the top's ports in JSON
  (:mod:`.rtl`); before it packages, a study's generated headers, framework pin and tree
  are checked and the parameters read back from the packaged headers (:mod:`.vouch`).
- :func:`export_cmodel` (``asp export cmodel UNIT --out DIR``): the same closure built by
  Verilator into a C++ model with a small class (reset, clock step, port access by name,
  stream and memory-port helpers) and an example harness that runs one golden call of two frames
  (:mod:`.cmodel`).
"""

from __future__ import annotations

from .cmodel import export_cmodel
from .rtl import ExportError, ExportUsage, export_rtl, resolve

__all__ = ["ExportError", "ExportUsage", "export_cmodel", "export_rtl", "resolve"]
