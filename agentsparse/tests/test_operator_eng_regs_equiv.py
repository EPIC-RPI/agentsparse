"""``rtl/op_eng_regs.sv`` for 16 engines or fewer is the module it was before the 32-engine
change (bank decode by ``0x100 <= word < 0x100 + 16 N`` instead of
``word[9:8] == 1 && word[7:4] < N``; the reset as a loop), proven with ``asp equiv
--against`` (``verify/seqequiv.py``: a miter of the two copies, every output equal in
every cycle after reset, abc pdr). Without it, a
kernel of N <= 16 engines generates the same files but builds a different source.

``asp equiv --against`` compares a study's module with itself at a git revision, so the
test makes a scratch rtl study: ``hw/rtl/op_eng_regs.sv`` as it was before the change
(``tests/data/op_eng_regs_before_32_engines.sv``, copied byte for byte) committed with one
wrapper per point (``eng_regs_n<N>_w<WR_PORT>``, the parameters bound), the current file
in the working tree, the slot's generated headers beside them. A mutation of the current
write decode (one word off) is a counterexample."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.flow import params
from agentsparse.harness.operator import kernel
from agentsparse.harness.operator.model import config
from agentsparse.verify import prove, seqequiv

TOOLS = prove.tools()
# op_eng_regs.sv as it was before the 32-engine change (a copy: a fresh export carries
# no history to read it from)
BEFORE = Path(__file__).parent / "data" / "op_eng_regs_before_32_engines.sv"
RTL = kernel.RTL_DIR / "op_eng_regs.sv"
# WR_PORT reaches ENG_INFO only: both values up to 8 engines, 16 engines with a write port
POINTS = [*((n, w) for n in (1, 2, 4, 8) for w in (0, 1)), (16, 1)]
# abc pdr on this host (loaded): N = 4 about 50 s, N = 8 about 190 s, N = 16 more than the
# 600 s default (the miter holds both copies' 9 x 32-bit words per engine): 8 and 16 run
# in the nightly tier
SLOW = {8, 16}
TIMEOUT = {16: 3600}
# the write decode moved by one word: word 0x101 of the bank is engine 0's entry 1 base low
MUTATION = ("assign w_rel    = awaddr_q - RI_W'(16'h100);",
            "assign w_rel    = awaddr_q - RI_W'(16'h101);")


needs = pytest.mark.skipif(not (TOOLS["ok"] and shutil.which("git")),
                           reason=f"yosys with read_slang, sby, z3 ({TOOLS['missing']}) and "
                           "git")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=root, check=True, capture_output=True, text=True).stdout


def wrapper(n: int, w: int) -> str:
    name = f"eng_regs_n{n}_w{w}"
    return f"""`include "mp_params.svh"
`include "op_params.svh"

module {name} (
    input logic clk,
    input logic rst_n,
    input logic s_awvalid, s_awready,
    input logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input logic s_wvalid, s_wready,
    input logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input logic s_bvalid, s_bready, s_arvalid, s_arready,
    input logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic [`MP_AXIL_DATA_W-1:0] rdata,
    output logic [{n}*3*`MP_ADDR_W-1:0] e_opnd_base,
    output logic [{n}*3*`OP_OPND_BYTES_W-1:0] e_opnd_bytes,
    input logic [{n}*32-1:0] e_requests,
    input logic [{n}*`MP_CNT_W-1:0] e_beats,
    input logic [{n}*`MP_CNT_W-1:0] e_active,
    input logic [{n}*16-1:0] e_occ_max,
    input logic [{n}*16-1:0] e_wr_acks
);
  op_eng_regs #(.N_ENG({n}), .UNIT_IDX(3), .WR_PORT(1'b{w})) u_regs (.*);
endmodule
"""


def _study(tmp: Path) -> Path:
    """The scratch study, its first commit holding the version before the change."""
    root = tmp / "s"
    rtl = root / "hw" / "rtl"
    (root / "model").mkdir(parents=True)
    (rtl / "gen").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "eng_regs_n2_w0"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W": 4}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    params.mirror_check(root, "rtl", {}, rtl / "gen", regen=True)
    config.emit(rtl / "gen")  # op_params.svh, mp_params.svh: the slot's defaults
    (rtl / "op_eng_regs.sv").write_text(BEFORE.read_text())
    for n, w in POINTS:
        (rtl / f"eng_regs_n{n}_w{w}.sv").write_text(wrapper(n, w))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "op_eng_regs before the 32-engine change")
    return root


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _study(tmp_path_factory.mktemp("eng_regs_equiv"))


def _equiv(root: Path, n: int, w: int) -> dict:
    return seqequiv.run(root, f"eng_regs_n{n}_w{w}", against="HEAD", seq=True, record=False,
                        timeout=TIMEOUT.get(n, 600), echo=None)


@needs
@pytest.mark.parametrize("n,w", [pytest.param(n, w, marks=pytest.mark.slow_sim)
                                 if n in SLOW else (n, w) for n, w in POINTS])
def test_eng_regs_equal_to_before_the_32_engine_change(study, n, w):
    (study / "hw" / "rtl" / "op_eng_regs.sv").write_text(RTL.read_text())
    out = _equiv(study, n, w)
    assert out["verdict"] == "equal", out


@needs
def test_a_write_decode_off_by_one_word_differs(study):
    text = RTL.read_text()
    assert MUTATION[0] in text
    (study / "hw" / "rtl" / "op_eng_regs.sv").write_text(text.replace(*MUTATION))
    out = _equiv(study, 4, 0)
    assert out["verdict"] == "differ", out
    assert any("a_equal_e_opnd" in f for f in out["proof"]["failed"]), out
