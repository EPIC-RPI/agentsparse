import json
from pathlib import Path

import pytest

from agentsparse import arch

EX = Path(__file__).parent.parent / "docs" / "examples"


def test_example_manifest_loads():
    a = arch.load(EX / "arch_u280_attention.json")
    assert a["slots"]["attention_cu"]["count"] == 4 and arch.validate(a) == []


def test_validate_reports_problems():
    p = arch.validate(
        {"name": "x", "platform": {}, "slots": {"s": {"budget": {"lutz": 1}, "count": 0}}}
    )
    assert any("clk_mhz" in m for m in p) and any("unknown keys" in m for m in p)
    assert any("count" in m for m in p)
    with pytest.raises(ValueError):
        arch.load(Path(__file__))  # not JSON


def test_check_against_vivado_result_post_route():
    a = arch.load(EX / "arch_u280_attention.json")
    r = json.loads((EX / "vivado_ooc_result.json").read_text())  # tiny unit, easily fits
    v = arch.check(r, a, "attention_cu")
    assert v["ok"] and v["basis"] == "post-route (OOC)" and v["estimated"] is False
    assert "post-route" in v["note"] and "post-synthesis" not in v["note"]
    assert v["resources"]["lut"]["used"] == 29 and v["clock"]["ok"] is True
    assert v["device_fraction_all_instances"]["lut"] == round(29 * 4 / 1303680, 4)


def test_check_flags_budget_miss_and_estimates():
    a = arch.load(EX / "arch_u280_attention.json")
    hls = {
        "resources": {"LUT": 97707, "FF": 77033, "DSP": 307, "BRAM_18K": 98, "URAM": 1},
        "estimated_clock_ns": 2.615,
    }
    v = arch.check(hls, a, "attention_cu")
    assert v["ok"] is False and v["estimated"] is True and v["basis"] == "csynth estimate"
    assert v["resources"]["lut"]["ok"] is False and v["resources"]["dsp"]["ok"] is True
    assert v["clock"]["achieved_mhz"] == 382.4 and v["clock"]["ok"] is True
    y = {
        "estimated": True,
        "utilization": {"lut": 100, "ff": 50, "carry": 1, "dsp": 0, "bram": 0, "uram": 0},
    }
    v = arch.check(y, a, "attention_cu")
    assert (
        v["ok"] and v["basis"] == "yosys estimate" and v["resources"]["bram_tiles"]["used"] is None
    )
    assert "unknown slot" in arch.check(y, a, "nope")["error"]


LEGACY = {
    "anchor": "u280-attn-unit-4cu",
    "part": "xcu280-fsvh2892-2L-e",
    "slot": {
        "name": "cu",
        "clock_mhz": 300,
        "interface": {"control": "s_axilite", "data": "m_axi", "hbm_channels": [0, 1, 2],
                      "rtl": {"clock": "clk", "reset": "rst_n"}},
        "budget": {"lut": 48506, "lut_as_memory": 4244, "ff": 55920, "bram_tiles": 69,
                   "uram": 1, "dsp": 307},
    },
}


def test_load_rejects_legacy_single_slot_manifest(tmp_path):
    f = tmp_path / "arch.json"
    f.write_text(json.dumps(LEGACY))
    with pytest.raises(ValueError, match="missing top-level key 'slots'"):
        arch.load(f)


def test_post_synthesis_note_and_slot_clock():
    a = arch.load(EX / "arch_u280_attention.json")
    r = json.loads((EX / "vivado_ooc_result.json").read_text())
    r = {**r, "impl": None}
    v = arch.check(r, a, "attention_cu")
    assert v["basis"] == "post-synthesis (OOC)" and "post-synthesis" in v["note"]
    a["slots"]["attention_cu"]["clk_mhz"] = 5000
    assert arch.check(r, a, "attention_cu")["clock"]["ok"] is False


def test_check_interface_rtl_and_hls(tmp_path):
    a = {
        "name": "u280-attn-unit-4cu",
        "platform": {"part": "xcu280-fsvh2892-2L-e", "clk_mhz": 300},
        "slots": {"cu": {"interface": LEGACY["slot"]["interface"],
                         "budget": LEGACY["slot"]["budget"]}},
    }
    sv = tmp_path / "u.sv"
    sv.write_text("module u (\n  input  logic clk,\n  input  logic rst_n,  // reset\n"
                  "  output logic [3:0] q\n);\nendmodule\n")
    assert arch.check_interface(a, "cu", "rtl", [sv])["ok"] is True
    sv.write_text("module u (input logic clock, output logic q);\nendmodule\n")
    assert arch.check_interface(a, "cu", "rtl", [sv])["ok"] is False
    cpp = tmp_path / "top.cpp"
    cpp.write_text("#pragma HLS INTERFACE m_axi port=x bundle=gmem0\n"
                   "#pragma HLS INTERFACE s_axilite port=return\n")
    assert arch.check_interface(a, "cu", "hls", [cpp])["ok"] is True
