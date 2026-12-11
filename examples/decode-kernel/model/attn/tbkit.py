"""Small testbench helpers shared by the study's cocotb benches (not a golden model).

``monitor``: the protocol monitor on streams whose payload is not ``<s>_data``
(``OperatorUnitEnv.attach_monitors`` takes no ``fields``), stepped by the
environment's loop as ``attach_monitors`` does it."""

from __future__ import annotations

from typing import Any


def monitor(env: Any, fields: dict[str, list[str]]) -> Any:
    from agentsparse.harness.lib.monitor import attach

    mon = attach(env.dut, streams=list(fields), fields=fields)
    mon.stop()
    env.monitors.append(mon)
    return mon
