"""``asp lint``: the understandable-hardware contract (docs/contracts/hardware-style.md).

Python entry points::

    from agentsparse import lint
    report = lint.lint_study(root)          # every rule over a study (study.md layout)
    report = lint.lint_files(["hw/rtl/"])   # per-file rules over loose files or directories
    report.ok, report.violations, report.counts(), report.summary(), report.to_dict()
    lint.headers(root)  # {module: {function, golden, latency, interfaces, parameters, file, ...}}
    lint.headers.interfaces("hw/rtl/x.sv")  # parsed Interfaces: groups (None: free-form tag)
    lint.headers.latency("hw/rtl/x.sv", {"N_IN": 64})  # Latency: expression at a point

Coverage, by rule (``asp lint --rules`` prints the table with every limit):

- checked fully: S1, S10, S11 (when the tools are present), H3, H4, WAIVER
- checked partly: G1, G2, G3, G4, S2, S3, S4, S5, S6, S7, S8, S9, S12, H1, H2, H5, H6
- not checked: G5 (not decidable statically), H7 (the regression compiles and runs the core)

The checks are static. SystemVerilog rules on statements, declarations and instances (S1,
S3-S7, S9, S10) read Verilator's own tree of each file after linking (``vtree.py``); the
header, literals as written, attributes and comments (S2, S8, part of S3 and S9, S11's
``lint_off``) read a tokenizer (comments and strings stripped, ``ifdef`` evaluated with
``SYNTHESIS`` defined, as for the tree) and a token outline of each module; S6 across the
hierarchy, S14 and S15 read yosys's flattened netlist; S13 Verilator's width-resolved tree.
C++ goes through a tokenizer and a function/loop finder; Python (golden models, tests)
through ``ast``, never imported. When a rule cannot be decided for a construct it is not
reported: lint prefers a miss to a false report. A tool that is absent or broken, or a file
Verilator writes no tree for, leaves its rules a gap (exit 3), never a pass.
"""

from __future__ import annotations

from .core import headers, lint_files, lint_study
from .headers import interfaces, latency
from .report import LintReport, Violation
from .rules import RULES, Rule

# ``lint.headers`` is the study-wide function; the per-file readers hang off it as well, so
# ``lint.headers.interfaces(path)`` and ``lint.headers.latency(path, params)`` work as
# spelled (they are also ``lint.interfaces`` / ``lint.latency`` and live in
# ``agentsparse.lint.headers``).
headers.interfaces = interfaces  # type: ignore[attr-defined]
headers.latency = latency  # type: ignore[attr-defined]

__all__ = ["RULES", "LintReport", "Rule", "Violation", "headers", "interfaces", "latency",
           "lint_files", "lint_study"]
