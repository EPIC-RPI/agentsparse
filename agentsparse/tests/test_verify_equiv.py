"""asp equiv: every input of a combinational module against its golden function."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from agentsparse.hwtools.site import tool_path
from agentsparse.verify import equiv

FIXTURES = Path(__file__).parent / "fixtures" / "verify"


def test_golden_outputs_vectorised_and_scalar() -> None:
    plist = [{"name": "a", "direction": "input", "width": 2, "signed": False},
             {"name": "b", "direction": "input", "width": 2, "signed": True},
             {"name": "y", "direction": "output", "width": 3, "signed": False}]
    vec = equiv.golden_outputs(lambda a, b: a + b, plist, 4)
    scalar = equiv.golden_outputs(lambda a, b: int(a) + int(b) if isinstance(a, int)
                                  else (_ for _ in ()).throw(TypeError()), plist, 4)
    # input index i: a = i & 3 (low bits), b = signed (i >> 2)
    want = np.array([((i & 3) + ((i >> 2) - 4 if i >> 2 >= 2 else i >> 2)) & 7
                     for i in range(16)])
    assert (vec[0] == want).all() and (scalar[0] == want).all()


def test_golden_output_count_must_match() -> None:
    plist = [{"name": "a", "direction": "input", "width": 1, "signed": False},
             {"name": "y", "direction": "output", "width": 1, "signed": False},
             {"name": "z", "direction": "output", "width": 1, "signed": False}]
    with pytest.raises(equiv.EquivError, match="returns 1 value"):
        equiv.golden_outputs(lambda a: a, plist, 1)


needs = pytest.mark.skipif(tool_path("yosys") is None or tool_path("verilator") is None,
                           reason="yosys/Verilator not installed")


def _copy(tmp_path: Path, name: str) -> Path:
    dst = tmp_path / name
    shutil.copytree(FIXTURES / name, dst)
    return dst


@needs
def test_equiv_passes_with_the_header_golden(tmp_path: Path) -> None:
    study = _copy(tmp_path, "comb_abs")
    r = equiv.run(study, "abs_mag", echo=None)
    assert r["ok"] and r["vectors"] == 256 and r["golden"] == "model/absval.py::magnitude"
    from agentsparse import results

    rec = results.load(study)[-1]
    assert rec["tier"] == "sim_rtl" and rec["metrics"]["vectors"]["value"] == 256
    assert rec["metrics"]["bit_exact"]["value"] is True


@needs
def test_equiv_finds_the_one_wrong_input(tmp_path: Path) -> None:
    study = _copy(tmp_path, "comb_abs")
    r = equiv.run(study, "abs_mag", golden="model/absval.py::magnitude_wrapped",
                  record=False, echo=None)
    assert not r["ok"] and r["mismatches"] == 1
    assert r["examples"][0]["input"] == "0x80" and r["examples"][0]["mag"]["rtl"] == 128


@needs
def test_equiv_refuses_state_and_width(tmp_path: Path) -> None:
    seq = _copy(tmp_path, "sim_synth_mismatch")
    r = equiv.run(seq, "code_select", record=False, echo=None)
    assert not r["ok"] and "not combinational" in r["error"]
    comb = _copy(tmp_path, "comb_abs")
    r = equiv.run(comb, "abs_mag", max_bits=4, record=False, echo=None)
    assert not r["ok"] and "over the limit" in r["error"]


SIGNED_POP = """// Module:     signed_pop
// Function:   Ones of a signed element (vendored popcount) and its sign.
// Golden:     model/absval.py::signed_pop
// Latency:    combinational
// Interfaces: value (signed element in), ones and neg out; no handshake
// Parameters: DATA_W

`include "params.svh"

module signed_pop (
    input  logic signed [`DATA_W-1:0] value,
    output logic        [`DATA_W:0]   ones,
    output logic                      neg
);
  popcount #(
      .INPUT_WIDTH(`DATA_W)
  ) u_pop (
      .data_i    (value),
      .popcount_o(ones)
  );
  assign neg = value[`DATA_W-1];
endmodule
"""
SIGNED_POP_GOLDEN = '''

def signed_pop(value):
    """Ones of the element's two's complement and its sign; the element must be signed."""
    v = np.asarray(value, dtype=np.int64)
    if v.size and (v.min() < -(1 << (DATA_W - 1)) or v.max() >= 1 << (DATA_W - 1)):
        raise ValueError(f"elements must fit the signed {DATA_W}-bit range")
    u = v & ((1 << DATA_W) - 1)
    ones = sum((u >> k) & 1 for k in range(DATA_W))
    return ones, (v < 0).astype(np.int64)
'''


@needs
def test_a_vendored_cell_elsewhere_in_the_study_does_not_change_the_read(tmp_path: Path) -> None:
    """Reproduces the template's `asp equiv abs_mag` failure ("elements must fit the
    signed 16-bit range"): one file of the study uses a vendored cell, so the whole design
    was read through slang, whose netlist drops `signed` on ports. The module is now read
    with only the files it needs."""
    study = _copy(tmp_path, "comb_abs")
    shutil.copy(Path(__file__).parent / "fixtures" / "lint" / "good_S15" / "soft_registered.sv",
                study / "hw" / "rtl")
    r = equiv.run(study, "abs_mag", record=False, echo=None)
    assert r["ok"], r


@needs
def test_signed_ports_through_slang_come_from_verilator(tmp_path: Path) -> None:
    """A module that itself holds a vendored cell is read through slang; its signed input
    is still fed as signed (Verilator's tree says so)."""
    study = _copy(tmp_path, "comb_abs")
    (study / "hw" / "rtl" / "signed_pop.sv").write_text(SIGNED_POP)
    with (study / "model" / "absval.py").open("a") as fh:
        fh.write(SIGNED_POP_GOLDEN)
    r = equiv.run(study, "signed_pop", record=False, echo=None)
    assert r["ok"] and r["vectors"] == 256, r


@needs
def test_a_module_no_file_declares(tmp_path: Path) -> None:
    r = equiv.run(_copy(tmp_path, "comb_abs"), "nowhere", record=False, echo=None)
    assert not r["ok"] and "no file of hw/rtl declares module nowhere" in r["error"]
