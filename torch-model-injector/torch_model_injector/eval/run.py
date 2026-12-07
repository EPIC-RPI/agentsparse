"""``tmi-eval``: the original single-run entry point, now a thin layer over ``Evaluator``.

Kept for scripts that call ``evaluate(...)`` or the ``tmi-eval`` command; new
code should use ``tmi eval`` (``torch_model_injector.cli``) or ``Evaluator``
directly, which load the model once for a whole sweep.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .evaluator import Evaluator


def evaluate(
    model_id: str,
    tasks: list[str],
    policy_spec: dict[str, Any] | list[dict[str, Any]] | None = None,
    *,
    limit: int | float | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    batch_size: int | str = "auto",
    max_length: int | None = None,
    metadata: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run lm-eval on ``model_id`` with an optional injected policy spec; one result document."""
    ev = Evaluator(
        model_id, device=device, dtype=dtype, batch_size=batch_size, max_length=max_length
    )
    try:
        return ev.run(tasks, policy_spec, limit=limit, metadata=metadata, output_path=output_path)
    finally:
        ev.close()


def main() -> None:
    from ..cli import main as cli_main

    cli_main(["eval", *sys.argv[1:]])


if __name__ == "__main__":
    main()
