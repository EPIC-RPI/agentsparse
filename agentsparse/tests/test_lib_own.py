"""The library's sparse-ML datapath modules (ours, lifted from the best existing
copies): each simulated against its golden model at three parameter points with random
input gaps and output stalls, odd and non-power-of-two counts included (the lane counts
a copied fan-4 tree silently dropped). The first point is in the merge tier, the others
nightly, except MERGE_EXTRA: the one point of a parameter branch the first point leaves
out."""

import json
import random

import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.lib.model.asp_rom import init_literal

AVAILABLE, WHY = cocotb_run.available()

POINTS = {
    "asp_adder_tree": [{"N": 40, "W": 8, "R": 2}, {"N": 1, "W": 8, "R": 1},
                       {"N": 7, "W": 16, "R": 1}],
    "asp_mac_lanes": [{"N": 40, "AW": 8, "BW": 8, "ACC_W": 32, "DSP": 0},
                      {"N": 1, "AW": 8, "BW": 8, "ACC_W": 16, "DSP": 0},
                      {"N": 7, "AW": 4, "BW": 12, "ACC_W": 20, "DSP": 1}],
    # the registered stages: the first point of each is in the merge tier too
    "asp_mac_lanes_pipe": [{"N": 40, "AW": 8, "BW": 8, "ACC_W": 32, "DSP": 1, "PIPE": 2},
                           {"N": 1, "AW": 8, "BW": 8, "ACC_W": 16, "DSP": 0, "PIPE": 1},
                           {"N": 7, "AW": 4, "BW": 12, "ACC_W": 20, "DSP": 1, "PIPE": 1},
                           {"N": 3, "AW": 8, "BW": 8, "ACC_W": 18, "DSP": 0, "PIPE": 2},
                           # ACC_W < AW + BW: the signed add cuts the product
                           {"N": 3, "AW": 8, "BW": 8, "ACC_W": 12, "DSP": 1, "PIPE": 1},
                           # the same with AW != BW: lane i of in_b is bits [i*BW +: BW],
                           # not [i*AW +: BW] (equivalent while AW = BW)
                           {"N": 3, "AW": 4, "BW": 12, "ACC_W": 12, "DSP": 1, "PIPE": 1}],
    "asp_rom": [{"AW": 4, "DW": 8, "SEED": 1}, {"AW": 1, "DW": 1, "SEED": 2},
                {"AW": 9, "DW": 13, "SEED": 3}],
    "asp_histogram": [{"N_BINS": 16, "CNT_W": 8}, {"N_BINS": 2, "CNT_W": 3},
                      {"N_BINS": 10, "CNT_W": 5}],
    "asp_kth_scan": [{"N_BINS": 16, "CNT_W": 8}, {"N_BINS": 2, "CNT_W": 4},
                     {"N_BINS": 11, "CNT_W": 6}],
    "asp_tie_select": [{"MAG_W": 4, "CNT_W": 8, "DW": 8}, {"MAG_W": 1, "CNT_W": 2, "DW": 1},
                       {"MAG_W": 7, "CNT_W": 6, "DW": 13}],
    "asp_burst_cut": [{"ADDR_W": 64, "LEN_W": 16, "BEAT_BYTES": 32, "PAGE_BYTES": 4096,
                       "MAX_BURST": 64, "MAX_OUT": 4},
                      {"ADDR_W": 20, "LEN_W": 9, "BEAT_BYTES": 4, "PAGE_BYTES": 64,
                       "MAX_BURST": 3, "MAX_OUT": 1},
                      {"ADDR_W": 33, "LEN_W": 12, "BEAT_BYTES": 64, "PAGE_BYTES": 4096,
                       "MAX_BURST": 16, "MAX_OUT": 7}],
    "asp_rst_bridge": [{}],
    # the stream face on the vendored fable5_llm units (ROM_FILE: lib.param_value)
    "asp_fx_stream": [{"RSQRT": 0, "ROM_FILE": "lib:third_party/fable5_llm/rtl/roms/recip_rom.hex"},
                      {"RSQRT": 1, "ROM_FILE": "lib:third_party/fable5_llm/rtl/roms/rsqrt_rom.hex"},
                      {"RSQRT": 0, "ROM_FILE": "lib:third_party/fable5_llm/rtl/roms/recip_rom.hex",
                       "N": 3000, "IDLE": 0.6, "STALL": 0.7}],
    # the wider SiLU: the table range, the measured gate range and random beyond
    # in the merge tier; all 2**21 inputs nightly
    "asp_silu": [{"RANGE": "table"}, {"RANGE": "full", "IDLE": 0.05, "STALL": 0.05}],
}
TB_ONLY = {"SEED"}
# bench-only parameters of one module (N is a module parameter elsewhere)
TB_ONLY_OF = {"asp_fx_stream": {"N", "IDLE", "STALL"},
              "asp_silu": {"RANGE", "IDLE", "STALL"}}


def rom_contents(p: dict) -> list[int]:  # the same draw as tb/asp_rom/test_asp_rom.py
    r = random.Random(int(p.get("SEED", 1)))
    return [r.getrandbits(int(p["DW"])) for _ in range(1 << int(p["AW"]))]


ALIAS = {"asp_mac_lanes_pipe": "asp_mac_lanes"}  # more points of one module


def run_own(top: str, params: dict, build_dir) -> dict:
    top = ALIAS.get(top, top)
    skip = TB_ONLY | TB_ONLY_OF.get(top, set())
    gparams = {k: lib.param_value(v) for k, v in params.items() if k not in skip}
    if top == "asp_rom":
        gparams["INIT"] = init_literal(rom_contents(params), int(params["AW"]),
                                       int(params["DW"]))
    return cocotb_run.run(top=top, sources=lib.with_library([lib.RTL_DIR / f"{top}.sv"]),
                          test_module=f"test_{top}", test_dir=lib.TB_DIR / top,
                          build_dir=build_dir, parameters=gparams,
                          env={"ASP_TB_PARAMS": json.dumps(params)})


CASES = [(m, k, p) for m, pts in POINTS.items() for k, p in enumerate(pts)]
# RSQRT = 1 (the fx_rsqrt cell); PIPE = 1 (product register, no operand register) with
# ACC_W < AW + BW (the add cuts the product) and AW != BW (the lane slices of a and b
# differ); its AW = BW twin, point 4, is nightly
MERGE_EXTRA = {("asp_fx_stream", 1), ("asp_mac_lanes_pipe", 5)}


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
@pytest.mark.parametrize(("module", "k", "params"), [
    pytest.param(m, k, p, marks=pytest.mark.sim if k == 0 or (m, k) in MERGE_EXTRA
                 else pytest.mark.slow_sim)
    for m, k, p in CASES], ids=[f"{m}-{k}" for m, k, _ in CASES])
def test_own_module(module, k, params, tmp_path):
    r = run_own(module, params, tmp_path)
    assert r["ok"], r.get("error") or r.get("log_tail") or r
