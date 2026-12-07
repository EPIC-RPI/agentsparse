"""``asp harness stall``: a generated dataflow task's RTL (Vitis HLS ``syn/verilog``, a TAPA
``hdl/``) under seeded back-pressure on every stream, its output words compared with C
simulation's, and a watchdog that names the blocked streams and the internal FIFOs' states
when it hangs (``docs/harnesses.md``, "Back-pressure check of a generated task"; design
``docs/design/hls-stall-check.md``).

One job per module: ``ports`` (Verilator's elaborated tree: top ports, instance tree),
``spec`` (the interface description), ``fifos`` (internal FIFOs by name), ``words``
(stream files), ``bench`` (the generated bench), ``report`` (its report lines, the text
report), ``run`` (one check), ``cli`` (the subcommand), ``step`` (the check as the
``stall`` step of an hls study's ``asp regress``, with ``study.toml [stall]``).
"""

from .ports import StallError

__all__ = ["StallError"]
