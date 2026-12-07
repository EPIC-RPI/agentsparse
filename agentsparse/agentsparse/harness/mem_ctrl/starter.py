"""``asp harness init`` for a mem-ctrl study: a read-data-slot unit to start from.

Writes, into a study created by ``asp new <dir> --flavor rtl --harness mem-ctrl``:

- ``hw/rtl/<unit>.sv``: a read-slot unit (a copy of the reference unit ``mc_rd_mask``
  under the study's name: it clears the low K bits of every 16-bit element; replace its
  behaviour, golden function first);
- ``hw/rtl/gen/mc_params.svh`` (and ``mp_params.svh``): the harness headers (generated);
- ``model/<unit>.py``: the golden function ``beat(data, cfg, p)``;
- ``model/test_<unit>.py``, ``tb/<unit>/test_<unit>.py``: its golden test and testbench;
- ``harness_points.json``: the points ``asp harness sim`` runs by default;
- a walkthrough section;

and sets ``[harness] name = "mem-ctrl"``, ``baseline = "mc_rd_pass"``, ``unit = "<unit>"``.
Existing files are never overwritten.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .model import config
from .sim.run import RTL_DIR

POINTS = [
    {"unit": "mp_passthrough", "point": {"beats": 8192}, "slot_cfg": 4, "port": "u280"},
    {"unit": "mp_index_gather", "point": {"pattern": "scattered", "n": 1024,
                                          "block_beats": 4, "seed": 1},
     "slot_cfg": 4, "port": "u280"},
]

MODEL = '''"""Golden model of hw/rtl/{unit}.sv, a unit in the read-data slot of the mem-ctrl
harness (a model memory controller). Started as a copy of the reference unit mc_rd_mask:
replace ``beat`` with the unit's behaviour first, then the RTL."""

from typing import Any

from agentsparse.harness.mem_ctrl.model import rd_mask


def beat(data: bytes, cfg: int, p: dict[str, Any]) -> bytes:
    """One read beat as the unit passes it to the return buffer (``cfg`` = slot_cfg)."""
    return rd_mask.mask_beat(data, cfg, p)
'''

TEST = '''"""Golden test of model/{unit}.py."""

import sys
from pathlib import Path

from agentsparse.harness.mem_ctrl.model import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from {unit} import beat  # noqa: E402


def test_beat_keeps_width_and_k0_is_identity():
    p = config.params()
    data = bytes(range(p["BEAT_BYTES"]))
    assert beat(data, 0, p) == data
    assert len(beat(data, 4, p)) == p["BEAT_BYTES"]
'''

TB = '''"""cocotb test of hw/rtl/{unit}.sv against model/{unit}.py::beat: every read beat leaves
with its entry, transformed as the golden function says, LATENCY cycles later."""

import importlib.util
import random
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.tb.common import P, reset

LATENCY = 1  # the unit's Latency: tag
_spec = importlib.util.spec_from_file_location(
    "golden", Path(__file__).resolve().parents[2] / "model" / "{unit}.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


@cocotb.test()
async def unit_matches_golden(dut):
    await reset(dut, {{"in_valid": 0, "in_data": 0, "in_slot": 0, "cfg": 0}})
    rng = random.Random(1)
    for cfg in (0, 4, 16):
        await RisingEdge(dut.clk)
        dut.cfg.value = cfg
        sent, got = [], []
        for cyc in range(200):
            await RisingEdge(dut.clk)
            v = int(rng.random() < 0.8 and cyc < 190)
            b, s = rng.randbytes(P["BEAT_BYTES"]), rng.randrange(P["QUEUE_DEPTH"])
            dut.in_valid.value, dut.in_slot.value = v, s
            dut.in_data.value = int.from_bytes(b, "little")
            await ReadOnly()
            if v:
                sent.append((cyc, s, golden.beat(b, cfg, P)))
            if int(dut.out_valid.value):
                got.append((cyc - LATENCY, int(dut.out_slot.value),
                            int(dut.out_data.value).to_bytes(P["BEAT_BYTES"], "little")))
        assert got == sent, f"cfg {{cfg}}"
'''

WALK = '''
## {unit}

**What it does.** A unit in the read-data slot of the model controller (mem-ctrl): every
DRAM read beat passes through it on its way to the return buffer. Started as a copy of
the reference unit `mc_rd_mask` (clears the low K = `cfg[4:0]` bits of each 16-bit
element).

**Why this shape.** DRAM read data cannot be back-pressured: the unit takes one beat
whenever one arrives, keeps its entry number with it, and has a fixed latency.

**Timing.** 1 cycle; one beat per cycle.
'''


def _set_harness(toml: Path, unit: str) -> None:
    text = toml.read_text()
    block = f'[harness]\nname     = "mem-ctrl"\nbaseline = "mc_rd_pass"\nunit     = "{unit}"\n'
    if re.search(r"^\[harness\]", text, re.M):
        text = re.sub(r"^\[harness\]\n(?:(?!\[)[^\n]*\n?)*", block + "\n", text, flags=re.M)
    else:
        text = text.rstrip() + "\n\n" + block
    toml.write_text(text)


def init(sd: Path, unit: str) -> dict[str, list[str]]:
    written: list[str] = []
    kept: list[str] = []

    def put(path: Path, text: str) -> None:
        if path.exists():
            kept.append(str(path))
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(str(path))

    rtl = (RTL_DIR / "mc_rd_mask.sv").read_text().replace("mc_rd_mask", unit)
    rtl = rtl.replace("model/rd_mask.py::mask_beat", f"model/{unit}.py::beat")
    put(sd / "hw" / "rtl" / f"{unit}.sv", rtl)
    gen = sd / "hw" / "rtl" / "gen"
    if not (gen / "mc_params.svh").exists():
        config.emit(gen)
        written.append(str(gen / "mc_params.svh"))
    put(sd / "model" / f"{unit}.py", MODEL.format(unit=unit))
    put(sd / "model" / f"test_{unit}.py", TEST.format(unit=unit))
    put(sd / "tb" / unit / f"test_{unit}.py", TB.format(unit=unit))
    put(sd / "harness_points.json", json.dumps(POINTS, indent=1) + "\n")
    walk = sd / "walkthrough.md"
    if walk.exists() and f"## {unit}" not in walk.read_text():
        walk.write_text(walk.read_text().rstrip() + "\n" + WALK.format(unit=unit))
        written.append(str(walk))
    _set_harness(sd / "study.toml", unit)
    written.append(str(sd / "study.toml"))
    return {"written": written, "kept": kept}


def study_slot(sd: Path | None) -> dict[str, Any]:
    """What a mem-ctrl study supplies: its read-slot unit, source and golden."""
    if sd is None:
        return {}
    from agentsparse import study as _study

    st = _study.load(sd)
    unit = st.harness.get("unit")
    if not unit:
        return {}
    from agentsparse.flow.regress import unit_sources

    out: dict[str, Any] = {"unit": str(unit), "sources": [
        str(p) for p in unit_sources(sd, str(unit), st.harness.get("sources", []))]}
    golden = sd / "model" / f"{unit}.py"
    if golden.is_file():
        out["golden"] = f"{golden}::beat"
    if (sd / "harness_points.json").is_file():
        out["points"] = str(sd / "harness_points.json")
    return out
