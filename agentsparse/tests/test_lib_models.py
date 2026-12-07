"""Golden models of the library's datapath modules (pure Python; the files beside them in
``harness/lib/model/`` are not under ``testpaths``), and the measurement wrapper that
times a module between registers."""

from agentsparse.harness.lib import measure
from agentsparse.harness.lib.model.test_asp_adder_tree import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_fx_stream import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_mac_lanes import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_rom import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_rst_bridge import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_silu import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_trio_burst import *  # noqa: F403
from agentsparse.harness.lib.model.test_fable5_fx import *  # noqa: F403


def test_port_width_of_a_sheet_type():
    assert measure._width("logic", {}) == 1
    assert measure._width("logic [AW-1:0]", {"AW": 10}) == 10
    assert measure._width("logic [$clog2(N)-1:0]", {"N": 16}) == 4
    assert measure._width("logic [X-1:0]", {}) is None


def test_register_wrapper_puts_every_port_behind_a_flop(tmp_path):
    src, _ = measure.design_of("asp_ram_sdp")
    top_file, top = measure.point_copy(src, {"AW": 4, "DW": 8}, tmp_path)
    wfile, wtop, bits = measure.register_wrapper("asp_ram_sdp", top_file, top,
                                                 {"AW": 4, "DW": 8})
    text = wfile.read_text()
    assert wtop == f"{top}__regs" and bits == 1 + 4 + 8 + 4 + 8
    assert "always_ff @(posedge clk) rd_addr_q <= rd_addr;" in text
    assert "always_ff @(posedge clk) rd_data_q <= rd_data_w;" in text
    assert f"{top} u_dut (.clk(clk), .wr_en(wr_en_q)" in text
