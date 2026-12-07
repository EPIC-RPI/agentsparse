"""Tests of model/st_starter.py."""

import sys
from pathlib import Path

from agentsparse.harness.stream.model.config import env_params

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_starter import job, run  # noqa: E402

P = env_params()


def test_run_keeps_every_bit():
    words = list(range(1, 9))
    out = run(words, P)
    total_in = sum(w << (P["IN_W"] * i) for i, w in enumerate(words))
    total_out = sum(w << (P["OUT_W"] * i) for i, w in enumerate(out))
    assert total_in == total_out


def test_job_is_consistent():
    j = job({"n": 100}, P)
    assert j.unit == "st_starter" and len(j.words) == 100 and j.expected == run(j.words, P)
