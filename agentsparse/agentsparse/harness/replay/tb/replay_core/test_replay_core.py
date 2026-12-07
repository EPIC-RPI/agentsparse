"""cocotb test of rtl/replay_core.sv on captured vectors.

The job comes from ``ASP_REPLAY_JOB`` (an ``.npz`` written by ``replay.run``: quantized
activation rows ``xs``, weight rows ``w``) and ``ASP_REPLAY_PARAMS`` (a JSON file of the
parameters, with the cell sidecar path in ``CELL``). Expected results come from
model/replay.py::replay_job with the cell's twin and expected cycles from
model/replay.py::job_cycles; nothing is derived here. A summary goes to ``ASP_TB_OUT``.
"""

from __future__ import annotations

import json
import os

import cocotb
import numpy as np

from agentsparse.harness import cells
from agentsparse.harness.replay.model import replay as golden
from agentsparse.harness.replay.sim import env

with open(os.environ["ASP_REPLAY_PARAMS"]) as _fh:
    P = json.load(_fh)
JOB = np.load(os.environ["ASP_REPLAY_JOB"])
CELL = cells.load(P["CELL"], P.get("CELL_PARAMS"))  # the cell at the run's point


@cocotb.test()
async def core_matches_golden_on_captured_rows(dut):
    xs, w = JOB["xs"].astype(np.int64), JOB["w"].astype(np.int64)
    lanes, acc_w = int(P["LANES"]), int(P["ACC_W"])
    n_chunks, rows = golden.chunks(xs.shape[1], lanes), w.shape[0]
    await env.reset(dut)
    await env.load(dut, golden.pack_words(w, lanes, int(P["W"])), weights=True)
    mismatches, examples, cycles = 0, [], []
    for s, x in enumerate(xs):
        await env.load(dut, golden.pack_words(x, lanes, int(P["W"])), weights=False)
        cycles.append(await env.run_job(dut, n_chunks, rows))
        got = np.array(await env.read_results(dut, rows, acc_w), dtype=np.int64)
        want = golden.replay_job(CELL.numerical, x, w, P)
        bad = np.flatnonzero(got != want)
        mismatches += int(bad.size)
        examples += [{"sample": s, "row": int(r), "rtl": int(got[r]), "golden": int(want[r])}
                     for r in bad[: max(0, 10 - len(examples))]]
    want_cycles = golden.job_cycles(rows, n_chunks, CELL.latency)
    summary = {
        "cell": CELL.name, "vectors": int(xs.shape[0] * rows), "mismatches": mismatches,
        "examples": examples, "jobs": int(xs.shape[0]), "rows": rows, "chunks": n_chunks,
        "cycles": cycles, "model_cycles": want_cycles,
    }
    with open(os.environ["ASP_TB_OUT"], "w") as fh:
        json.dump(summary, fh, indent=1)
    assert mismatches == 0, f"{mismatches} results differ from the golden model: {examples}"
    assert all(c == want_cycles for c in cycles), f"cycles {set(cycles)} != {want_cycles}"
