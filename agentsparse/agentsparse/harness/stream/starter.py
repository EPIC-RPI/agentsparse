"""``asp harness init`` for the stream harness: give a study a stream unit to start from.

Writes, into a study created by ``asp new <dir> --flavor rtl --harness stream``:

- ``hw/rtl/<unit>.sv``: a unit with the stream interface (a copy of the baseline
  ``st_passthrough`` under the study's name; replace its behaviour, golden function first);
- ``hw/rtl/gen/st_params.svh``: the harness header at the study's widths (the harness
  defaults, or ``IN_W`` / ``OUT_W`` / ``CFG_W`` from the study's ``model/config.py``);
- ``model/<unit>.py``: the golden function (``run``) and the harness job builder (``job``);
- ``model/test_<unit>.py``: its golden test;
- ``tb/<unit>/test_<unit>.py``: the unit's cocotb testbench (the harness's source and
  consumer in every mode, the protocol monitor on both streams);
- ``harness_points.json``: the points ``asp harness sim`` uses by default;

and sets ``[harness] name = "stream"``, ``baseline = "st_passthrough"``, ``unit = "<unit>"``
in study.toml. Existing files are never overwritten (the header is regenerated).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.starter import _set_harness

from .kernel import BUILTIN_UNITS, RTL_DIR
from .model import config

MODEL = '''"""Golden model of hw/rtl/{unit}.sv and its stream-harness job (agentsparse harness
stream). Started as a copy of the baseline: replace ``run`` with the unit's behaviour first,
then the RTL."""

from typing import Any

from agentsparse.harness.stream.model import passthrough
from agentsparse.harness.stream.model.job import StreamJob, input_frame


def run(words: list[int], p: dict[str, Any], cfg_user: int = 0) -> list[int]:
    """The output frame (OUT_W-bit words) for one input frame (IN_W-bit words)."""
    return passthrough.run(words, p)


def job(point: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The harness job at one point: knobs ``n`` (default 4096) and ``seed``, or a
    ``capture`` replayed through bridge."""
    frame, workload = input_frame(point, p)
    knobs = {{k: v for k, v in point.items() if k in ("n", "seed", "capture", "limit")}}
    return StreamJob(unit="{unit}", words=frame, cfg_user=0, expected=run(frame, p),
                     point=knobs or {{"n": len(frame)}}, workload=workload)
'''

MODEL_TEST = '''"""Tests of model/{unit}.py."""

import sys
from pathlib import Path

from agentsparse.harness.stream.model.config import env_params

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (this study's model/config.py: its IN_W, OUT_W, CFG_W)
from {unit} import job, run  # noqa: E402

P = env_params(config.PARAMS)  # the study's widths, not the harness defaults


def test_run_keeps_every_bit():
    words = list(range(1, 9))
    out = run(words, P)
    total_in = sum(w << (P["IN_W"] * i) for i, w in enumerate(words))
    total_out = sum(w << (P["OUT_W"] * i) for i, w in enumerate(out))
    assert total_in == total_out


def test_job_is_consistent():
    j = job({{"n": 100}}, P)
    assert j.unit == "{unit}" and len(j.words) == 100 and j.expected == run(j.words, P)
'''

TB = '''"""cocotb test of hw/rtl/{unit}.sv against model/{unit}.py::run, driven by the stream
harness's source and consumer in every mode, the protocol monitor on both streams."""

import sys
from pathlib import Path

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.stream.model.words import random_words
from agentsparse.harness.stream.tb.common import P, StreamEnv, start_clock_and_reset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from {unit} import run  # noqa: E402

MODES = [("full", "sink"), ("pattern", "throttled"), ("random", "check")]


@cocotb.test()
async def unit_matches_golden(dut):
    await start_clock_and_reset(dut)
    dut.cfg_user.value = 0
    mon = None
    for k, (src, con) in enumerate(MODES):
        for n in (1, 5, 200):
            words = random_words(n, P["IN_W"], 10 * k + n)
            env = StreamEnv(dut, words, source=src, consumer=con, seed=k)
            mon = mon or env.watch()
            await env.run()
            want = run(words, P)
            assert env.out == want, f"{{src}}/{{con}} n={{n}}"
            assert env.lasts == [len(want) - 1]
            await RisingEdge(dut.clk)
    mon.check()
'''

WALK = """

## {unit}

**What it does.** (Starter: a copy of the stream baseline.) Takes the input frame one word
per cycle through a registered skid stage and re-cuts it from `IN_W` to `OUT_W` bits.

**Why this shape.** Replace with the unit's reason for existing.

**Timing.** 1 cycle from an input handshake to `out_valid` (3 when packing, from the word
that completes a packed word: `asp_width`'s register and the FIFO's); one word per cycle.
"""


def study_params(root: Path) -> dict[str, Any]:
    """The harness parameters at the study's values (``model/config.py`` names)."""
    from .cli import harness_overrides

    return config.params(harness_overrides(root, {})[0] or None)


def init(study_root: str | Path, unit: str) -> dict[str, Any]:
    root = Path(study_root)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", unit):
        raise ValueError(f"unit name {unit!r}: lower case, digits and '_'")
    p = study_params(root)
    src = (RTL_DIR / "st_passthrough.sv").read_text()
    rtl = src.replace("st_passthrough", unit).replace(
        "Golden:     model/passthrough.py::run", f"Golden:     model/{unit}.py::run").replace(
        "// Golden-timing: model/passthrough.py::cycles\n", "").replace(
        "// Function:   The stream baseline unit:", "// Function:   Starter stream unit:")
    points = [{"unit": unit, "point": {"n": 4096}, "source": "full", "consumer": "sink",
               "with_baseline": True},
              {"unit": unit, "point": {"n": 1000, "seed": 1}, "source": "random",
               "consumer": "check", "with_baseline": True}]
    files = {
        root / "hw" / "rtl" / f"{unit}.sv": rtl,
        root / "hw" / "rtl" / "gen" / "st_params.svh": config.header_text(p),
        root / "model" / f"{unit}.py": MODEL.format(unit=unit),
        root / "model" / f"test_{unit}.py": MODEL_TEST.format(unit=unit),
        root / "tb" / unit / f"test_{unit}.py": TB.format(unit=unit),
        root / "harness_points.json": json.dumps(points, indent=1) + "\n",
    }
    if unit in BUILTIN_UNITS:  # a unit the package ships: only the header and points
        files = {path: t for path, t in files.items()
                 if path.name in ("harness_points.json", "st_params.svh")}
    written, kept = [], []
    for path, text in files.items():
        if path.exists() and path.name != "st_params.svh":
            kept.append(str(path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(str(path))
    walk = root / "walkthrough.md"
    if unit not in BUILTIN_UNITS and walk.is_file() and f"## {unit}" not in walk.read_text():
        walk.write_text(walk.read_text().rstrip("\n") + WALK.format(unit=unit))
        written.append(str(walk))
    toml_path = root / "study.toml"
    toml = toml_path.read_text()
    for key, value in (("name", "stream"), ("baseline", "st_passthrough"), ("unit", unit)):
        toml = _set_harness(toml, key, value)
    toml_path.write_text(toml)
    return {"written": written, "kept": kept, "unit": unit}
