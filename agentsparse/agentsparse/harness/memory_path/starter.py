"""``asp harness init``: give a study a memory-path unit to start from.

Writes, into a study created by ``asp new <dir> --flavor rtl --harness memory-path``:

- ``hw/rtl/<unit>.sv``: a unit with the harness interface (a copy of the pass-through
  baseline under the study's name: it reads ``cfg_len`` beats and forwards them; replace
  its behaviour, golden function first);
- ``hw/rtl/gen/mp_params.svh``: the harness header (generated, so the study's own lint and
  regression find it; the harness's runs put their own copy first on the include path);
- ``model/<unit>.py``: the golden functions (``run``) and the harness job builder (``job``);
- ``model/test_<unit>.py``: its golden test;
- ``tb/<unit>/test_<unit>.py``: the unit's cocotb testbench (the harness's unit
  environment: random request, response and output back-pressure);
- ``harness_points.json``: the points ``asp harness sim`` and ``asp deploy run`` use by
  default;

and sets ``[harness] name = "memory-path"``, ``baseline = "mp_passthrough"`` and
``unit = "<unit>"`` in study.toml. Existing files are never overwritten.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .kernel import BUILTIN_UNITS, RTL_DIR
from .model import config

BUILTIN_POINTS = {
    "mp_passthrough": [{"unit": "mp_passthrough", "point": {"beats": 65536}, "mode": "sink"}],
    "mp_index_gather": [
        {"unit": "mp_index_gather", "point": {"pattern": p, "n": 4096, "block_beats": 4,
                                              "seed": 1}, "mode": m, "with_baseline": m == "sink"}
        for p in ("contiguous", "scattered") for m in ("sink", "drain")],
}

MODEL = '''"""Golden model of hw/rtl/{unit}.sv and its memory-path job (agentsparse harness
memory-path). Started as a copy of the pass-through baseline: replace ``run`` with the
unit's behaviour first, then the RTL."""

from typing import Any

from agentsparse.harness.memory_path.model import passthrough
from agentsparse.harness.memory_path.model.job import Job


def run(image: bytes, cfg_len: int, p: dict[str, Any], base: int = 0
        ) -> tuple[list[tuple[int, int]], bytes]:
    """(requests in issue order, output stream) for one job."""
    return passthrough.run(image, cfg_len, p, base)


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """The harness job at one point: knobs ``beats`` (default 8192) and ``seed``."""
    n, seed = int(point.get("beats", 8192)), int(point.get("seed", 0))
    image = passthrough.image_for(n, p, seed)
    requests, expected = run(image, n, p)
    return Job(unit="{unit}", image=image, cfg_len=n, cfg_user=0, expected=expected,
               requests=requests, point={{"beats": n, "seed": seed}})
'''

MODEL_TEST = '''"""Tests of model/{unit}.py."""

import sys
from pathlib import Path

from agentsparse.harness.memory_path.model import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from {unit} import job, run  # noqa: E402

P = config.params()


def test_run_forwards_every_beat():
    image = bytes(range(256)) * 4
    requests, out = run(image, 32, P)
    assert out == image and sum(b for _, b in requests) == 32


def test_job_is_consistent():
    j = job({{"beats": 100}}, P)
    assert j.unit == "{unit}" and len(j.expected) == 100 * P["BEAT_BYTES"]
'''

TB = '''"""cocotb test of hw/rtl/{unit}.sv against model/{unit}.py::run, inside the harness's
unit environment (random request, response and output back-pressure)."""

import sys
from pathlib import Path

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.memory_path.model.passthrough import image_for
from agentsparse.harness.memory_path.tb.common import P, UnitEnv, start_clock_and_reset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from {unit} import run  # noqa: E402

BASE = 0x2_0000_0000


@cocotb.test()
async def unit_matches_golden(dut):
    await start_clock_and_reset(dut)
    for k, n in enumerate([1, 37, 300]):
        image = image_for(n, P, k)
        bb = P["BEAT_BYTES"]
        env = UnitEnv(dut, {{BASE + i: image[i:i + bb] for i in range(0, len(image), bb)}}, [],
                      seed=k)
        runner = cocotb.start_soon(env.run(40 * n + 100))
        await env.start_job(BASE, n, 0)
        await runner
        want_reqs, want_out = run(image, n, P, BASE)
        assert env.reqs == want_reqs and b"".join(env.out) == want_out, f"job {{k}}"
        assert env.dones == 1
        await RisingEdge(dut.clk)
'''


def _set_harness(toml: str, key: str, value: str) -> str:
    """Set ``key`` in ``[harness]`` (adding it when absent), keeping the rest."""
    lines = toml.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "[harness]"), None)
    if start is None:
        return toml.rstrip("\n") + f'\n\n[harness]\n{key} = "{value}"\n'
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
               len(lines))
    for i in range(start + 1, end):
        if re.match(rf"\s*{key}\s*=", lines[i]):
            comment = re.search(r"\s+#.*$", lines[i].rstrip("\n"))
            note = "  " + comment.group(0).strip() if comment else ""
            lines[i] = f'{key:<8} = "{value}"' + note + "\n"
            return "".join(lines)
    lines.insert(end if end == len(lines) or lines[end - 1].strip() else end - 1,
                 f'{key:<8} = "{value}"\n')
    return "".join(lines)


def init(study_root: str | Path, unit: str) -> dict[str, Any]:
    root = Path(study_root)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", unit):
        raise ValueError(f"unit name {unit!r}: lower case, digits and '_'")
    src = (RTL_DIR / "mp_passthrough.sv").read_text()
    rtl = src.replace("mp_passthrough", unit).replace(
        "Golden:     model/passthrough.py::run", f"Golden:     model/{unit}.py::run").replace(
        "// Function:   The memory-path baseline unit: reads",
        "// Function:   Starter memory-path unit (a copy of the baseline): reads")
    points = [{"unit": unit, "point": {"beats": 65536}, "mode": "sink", "with_baseline": True},
              {"unit": unit, "point": {"beats": 8192, "seed": 1}, "mode": "drain"}]
    if unit in BUILTIN_UNITS:
        # A unit the package ships (and every harness bitstream holds): only the points and
        # the study.toml entries; its RTL and golden model stay in the package.
        points = BUILTIN_POINTS[unit]
    files = {
        root / "hw" / "rtl" / f"{unit}.sv": rtl,
        root / "hw" / "rtl" / "gen" / "mp_params.svh": config.header_text(config.params()),
        root / "model" / f"{unit}.py": MODEL.format(unit=unit),
        root / "model" / f"test_{unit}.py": MODEL_TEST.format(unit=unit),
        root / "tb" / unit / f"test_{unit}.py": TB.format(unit=unit),
        root / "harness_points.json": json.dumps(points, indent=1) + "\n",
    }
    if unit in BUILTIN_UNITS:
        files = {p: t for p, t in files.items()
                 if p.name in ("harness_points.json", "mp_params.svh")}
    written, kept = [], []
    for path, text in files.items():
        if path.exists() and path.name != "mp_params.svh":
            kept.append(str(path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(str(path))
    walk = root / "walkthrough.md"
    if unit not in BUILTIN_UNITS and walk.is_file() and f"## {unit}" not in walk.read_text():
        walk.write_text(walk.read_text().rstrip("\n") + f"""

## {unit}

**What it does.** (Starter: a copy of the memory-path baseline.) Reads `cfg_len` beats
from `cfg_base` in maximum-length requests and forwards them unchanged.

**Why this shape.** Replace with the unit's reason for existing.

**Timing.** First request 1 cycle after `start`; a response beat leaves combinationally;
`done` 1 cycle after the last output beat.
""")
        written.append(str(walk))
    toml_path = root / "study.toml"
    toml = toml_path.read_text()
    for key, value in (("name", "memory-path"), ("baseline", "mp_passthrough"), ("unit", unit)):
        toml = _set_harness(toml, key, value)
    toml_path.write_text(toml)
    return {"written": written, "kept": kept, "unit": unit}
