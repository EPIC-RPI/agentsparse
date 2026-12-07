"""`asp replay run ...` with at most one Vivado and one OpenROAD job at a time.

usage: python scripts/replay_capped.py <asp replay run arguments>

The replay harness's cost step runs Vivado (two at a time) and the ASAP7 flows (two at a
time) in two pools side by side, so `--through asic-route` can hold four tool jobs; this
host's rule for this work is two. The wrapper narrows both pools to one worker and then runs
the CLI unchanged, so the records are exactly those `asp replay run` writes.
"""

from __future__ import annotations

import concurrent.futures
import sys

from agentsparse import cli
from agentsparse.harness.replay import run as replay_run


def _one_worker(*_args: object, **_kw: object) -> concurrent.futures.ThreadPoolExecutor:
    return concurrent.futures.ThreadPoolExecutor(1)


replay_run.VIVADO_JOBS = 1
replay_run.ThreadPoolExecutor = _one_worker  # type: ignore[assignment,misc]

if __name__ == "__main__":
    sys.exit(cli.main(["replay", "run", *sys.argv[1:]]))
