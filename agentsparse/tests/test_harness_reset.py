"""The registered cell reset the shells hand a unit (``harness/reset.py``): connected only to
a unit whose header declares ``rst_ni``, from a register of the shell (memory-path and
operator kernels, the soft-reset variant, a stream slot), and from the bench in the stream
simulation top; ``asp prove`` assumes it follows ``rst_n``."""

from pathlib import Path

from agentsparse.harness import reset
from agentsparse.harness.memory_path import kernel as mp_kernel
from agentsparse.harness.memory_path.model import config as mp_config
from agentsparse.harness.operator import kernel as op_kernel
from agentsparse.harness.operator.model import config as op_config
from agentsparse.harness.stream import kernel as st_kernel
from agentsparse.verify import prove

UNIT = """// Module: u_cells
module u_cells #(
    parameter int unsigned W = 8  // width ) not the end
) (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,  // the cells' reset
    input logic [$clog2(W)-1:0] x
);
endmodule
"""


def test_takes_rst_ni_reads_the_port_list_only(tmp_path):
    src = tmp_path / "u.sv"
    src.write_text(UNIT + "module other (input logic clk);\n  logic rst_ni;\nendmodule\n")
    assert reset.takes_rst_ni("u_cells", [src])
    assert not reset.takes_rst_ni("other", [src])  # a net of that name is no port
    assert not reset.takes_rst_ni("absent", [src, tmp_path / "missing.sv"])
    assert reset.units_taking_rst_ni(["u_cells", "other"], [src]) == {"u_cells"}
    out = tmp_path / "b.sv"
    out.write_text("module bridge (input logic clk, rst_n, output logic rst_ni);\nendmodule\n")
    assert not reset.takes_rst_ni("bridge", [out])  # an rst_ni output is no cell reset input


def _instance(top: str, inst: str) -> str:
    start = top.index(f" {inst} (")
    return top[start:top.index(");", start)]


def test_memory_path_top_connects_only_the_units_that_take_it():
    top = mp_kernel.generate_top("mp_k", ["mp_passthrough", "mp_dup"], mp_config.params(),
                                 {"mp_dup"})
    assert ".rst_ni(rst_ni)" in _instance(top, "u_unit1")
    assert "rst_ni" not in _instance(top, "u_unit0")
    assert ".rst_ni," in _instance(top, "u_control")


def test_operator_top_takes_the_soft_reset_copy_when_there_is_one():
    p = op_config.params()
    units = ["op_passthrough", "op_dense_small"]
    plain = op_kernel.generate_top("op_k", units, p, rst_ni_units={"op_dense_small"})
    assert ".rst_ni(rst_ni)" in _instance(plain, "u_unit1")
    assert "rst_ni" not in _instance(plain, "u_unit0")
    sr = op_kernel.generate_top("op_k", units, p, soft_reset=True,
                                rst_ni_units={"op_dense_small"})
    assert ".rst_ni(unit_rst_ni)" in _instance(sr, "u_unit1")
    assert ".unit_rst_ni" in _instance(sr, "u_soft_reset")


def test_write_build_finds_a_study_unit_with_the_port(tmp_path):
    src = tmp_path / "u_cells.sv"
    src.write_text(UNIT)
    gen = op_kernel.write_build(tmp_path / "b", ["op_passthrough", "u_cells"],
                                extra_sources=[src])
    assert ".rst_ni(rst_ni)" in _instance(Path(gen["top_file"]).read_text(), "u_unit1")


def test_stream_tops():
    top = st_kernel.generate_top("st_x", rst_ni=True)
    assert "input  logic                                rst_ni," in top
    assert ".rst_ni" in _instance(top, "u_unit")
    assert "rst_ni" not in st_kernel.generate_top("st_x", rst_ni=False)
    slot = st_kernel.generate_slot("st_x", rst_ni=True)
    assert "input  logic rst_ni" in slot and ".rst_ni" in _instance(slot, "u_unit")
    assert "rst_ni" not in st_kernel.generate_slot("st_x", rst_ni=False)


def test_prove_assumes_the_cell_reset_follows_rst_n():
    _, bind = prove.sby_config("m", [], [], {}, depth=4, timeout=10, rst_ni=True)
    assert f"bind m {prove.RST_NI_CHECKER}" in bind and ".rst_ni(rst_ni)" in bind
    _, plain = prove.sby_config("m", [], [], {}, depth=4, timeout=10)
    assert prove.RST_NI_CHECKER not in plain
    assert (prove.PROPS_DIR / f"{prove.RST_NI_CHECKER}.sv").is_file()
