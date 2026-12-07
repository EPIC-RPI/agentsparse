"""Card tier: ``asp xclbin run`` on the card, the helper against the real XRT.

``card`` tier (``scripts/run_tests.py --tier card``, by hand, with the card free): never in
the ci, merge or nightly tiers. Skipped unless ``ASP_XCLBIN_JOB`` names a job file whose
xclbin loads on the card as it is now, and unless the card can be read (``xbutil
examine``) and ``XILINX_XRT`` is set. Refused unless pytest's ``--basetemp`` is under
``/data/``: the runs write their outputs there (hundreds of MB for an LLM accelerator's
job), never on the nearly full root disk. The runs write no record, whatever the job says.
Do not wrap the run in ``flock`` of the card lock: the tests take it themselves.
``ASP_XCLBIN_STANDARD_CONTROL=1`` declares the job's control word at 0x0 a standard HLS
one (``[raw] standard_control``), so the helper checks idle before each run.

For a raw-register job the module also checks the stale done bit on the card,
holding the card lock across the whole sequence (the inner runs see
``ASP_CARD_LOCK_HELD=1``): a first run whose poll limit (1 ms) ends before the kernel is
done leaves the kernel finishing on its own, its done bit set; the next run must find that
bit before its start and clear it (by a read, by the job's ``after`` writes, or by the
start), and poll more than once; a third run finds no done bit at all, and its cycle count
(when the job reads one under the name ``cycles``) is within 1 % of the second run's.
Whatever happens, a last ordinary run leaves the card clean (done acknowledged, kernel
idle); the test fails, saying so, when that run fails.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.card

JOB = os.environ.get("ASP_XCLBIN_JOB", "")
needs_job = pytest.mark.skipif(not Path(JOB).is_file(),
                               reason="ASP_XCLBIN_JOB names no job file")


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    from agentsparse.hwtools import xclbin as xb

    base = Path(tmp_path_factory.getbasetemp()).resolve()
    if not str(base).startswith("/data/"):
        pytest.fail(f"--basetemp {base} is not under /data/: the runs write hundreds of MB "
                    "(give --basetemp=/data/<you>/...)")
    if not os.environ.get("XILINX_XRT"):
        pytest.skip("XILINX_XRT is not set (source the XRT setup script)")
    state = xb.card_state()
    if state.get("error") or not state.get("devices"):
        pytest.skip(f"no card readable: {state.get('error') or 'xbutil examine lists none'}")
    return state


def _job(outdir: Path, timeout_s: float | None = None):
    from agentsparse.foreign import job as jobmod

    job = jobmod.load(JOB)
    job.outdir = outdir
    if timeout_s is not None:
        job.timeout_s = timeout_s
    if job.raw is not None and os.environ.get("ASP_XCLBIN_STANDARD_CONTROL") == "1":
        job.raw.standard_control = True
    return job


def _whole(out) -> None:
    for name, c in out.checks.items():
        assert c["equal"], (name, c)
        assert c["bytes"] == c["planned_bytes"], (name, c)


@needs_job
def test_a_job_runs_on_the_card_and_every_output_is_compared_whole(ready, tmp_path):
    from agentsparse.foreign import runner

    out = runner.run(_job(tmp_path / "run"), record=False)
    assert out.ran, out.result.get("error")
    assert out.result["helper_exit"] == 0 and out.card_lock.startswith("taken")
    _whole(out)
    declared = out.job.raw is None or out.job.raw.standard_control
    assert out.result["idle_before_start"] == ("yes" if declared else "unknown")
    if out.job.raw is not None:
        assert out.result["polls"] > 1  # done was not seen at the first poll


@needs_job
def test_a_done_bit_left_by_a_timed_out_run_is_found_before_the_next_start(
        ready, tmp_path, monkeypatch):
    from agentsparse.foreign import runner

    if _job(tmp_path).raw is None:
        pytest.skip("not a raw-register job")
    with runner.CardLock(None, 600.0):  # the whole sequence, no other card user between
        monkeypatch.setenv(runner.LOCK_HELD_ENV, "1")
        problem = None
        try:
            first = runner.run(_job(tmp_path / "a", timeout_s=0.001), record=False)
            assert not first.ran and "done not seen" in first.result["error"]
            time.sleep(2.0)  # the kernel finishes on its own, its done bit set
            second = runner.run(_job(tmp_path / "b"), record=False)
            mask = second.job.raw.done[1]
            assert second.ran, second.result.get("error")
            assert second.result["done_before_start"] & mask, second.result
            assert second.result["stale_done_cleared_by"] in ("read", "after", "start")
            assert second.result["polls"] > 1
            _whole(second)
            third = runner.run(_job(tmp_path / "c"), record=False)
            assert third.ran and not third.result["done_before_start"] & mask
            assert third.result["polls"] > 1
            _whole(third)
            c2 = (second.result.get("registers") or {}).get("cycles")
            c3 = (third.result.get("registers") or {}).get("cycles")
            if c2 and c3:
                assert abs(c3 - c2) <= 0.01 * c2, (c2, c3)
        finally:
            # leave the card clean: an ordinary run acknowledges a held done (its own
            # pre-start clear) and ends with the job's after writes
            last = runner.run(_job(tmp_path / "last"), record=False)
            if not last.ran:
                problem = (f"the card may be left with a held done or a running kernel: the "
                           f"last ordinary run failed ({last.result.get('error')})")
                print(problem, file=sys.stderr)  # said even when the body failed first
        if problem:
            pytest.fail(problem)
