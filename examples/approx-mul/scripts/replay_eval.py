"""`asp replay eval ...` with the study's linear law kept in the specifications it writes.

usage: python scripts/replay_eval.py <asp replay eval arguments>

Why this exists: the framework's `accuracy.evaluate` reads the operand width from every
value of `spec.json`'s `quant` section and stops with an AttributeError on the `"law"`
entry (a string), so `asp replay eval` refuses a spec that states its linear law. This
study's spec states `"law": "div"`, the law its captures and evaluations use. The wrapper
hands `evaluate` the same `quant` mapping with `values()` restricted to the operand
entries; the specifications it writes (JSON) still carry the law, and the CLI runs
unchanged, so the records are exactly those `asp replay eval` writes.
"""

from __future__ import annotations

import sys

from agentsparse import cli
from agentsparse.harness.replay import accuracy


class _Quant(dict):
    def values(self):  # type: ignore[override]
        return [v for v in super().values() if isinstance(v, dict)]


_evaluate = accuracy.evaluate


def _with_law(*args, quant=None, **kw):
    return _evaluate(*args, quant=_Quant(quant) if quant else quant, **kw)


accuracy.evaluate = _with_law

if __name__ == "__main__":
    sys.exit(cli.main(["replay", "eval", *sys.argv[1:]]))
