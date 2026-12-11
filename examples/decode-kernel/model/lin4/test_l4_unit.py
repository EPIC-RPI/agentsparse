"""Tests of model/l4_unit.py: the harness job builder and its golden ``run``."""

import sys
from pathlib import Path

from agentsparse.harness.stream.model import config as st_config
from agentsparse.harness.stream.model.job import check

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l4  # noqa: E402
from l4_unit import SHAPES, decode_cfg, frame, job, run  # noqa: E402

# the harness parameters at the study's widths (the starter's env_params() gives the
# harness defaults, IN_W 32: a framework limitation noted by the study)
P = st_config.params({k: l4.P[k] for k in ("IN_W", "OUT_W", "CFG_W")})


def test_job_is_consistent_at_every_shape():
    for shape in SHAPES:
        j = job({"shape": shape, "rows": 3, "seed": 1}, P)
        check(j, P)
        xw, ww, rc = frame({"shape": shape, "rows": 3, "seed": 1})
        assert j.words == xw + ww and decode_cfg(j.cfg_user) == rc
        assert j.expected == run(j.words, P, j.cfg_user)
        assert j.expected == [w for w, _ in l4.lane_rows(xw, ww, rc)]


def test_run_gives_one_word_per_row():
    j = job({"shape": "toyD_qkv", "rows": 10, "port": 1}, P)
    assert len(j.expected) == 4                        # rows 1, 4, 7, 10 (10: padding)
    assert (j.expected[-1] >> 96) & 1 == 1
