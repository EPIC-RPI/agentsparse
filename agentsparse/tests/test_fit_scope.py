"""``asp fit link`` reads the right kernel of a platform link and says where its failing
endpoints are.

A TAPA link (its compute unit is named as the kernel, here the invented ``GridScan``,
not ``*_1``) was read as ``level0_i/ulp/hmss_0/inst/path_1/interconnect20_1/inst``: the old
scope pattern ``level0_i/ulp/*_1/inst`` matched across hierarchy levels. The scope now
comes from the link's metadata (the instance names); the Tcl that resolves it runs here
in ``tclsh`` against stubbed ``get_cells`` / ``get_property``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.flow import fit, fitparse

TCL = Path(fit.TCL_DIR) / "fit_scope.tcl"
TCLSH = shutil.which("tclsh")

# Children of level0_i/ulp in two links, as Vivado names them (platform blocks around the
# kernel, which has an ``inst`` below it)
OURS = ["level0_i/ulp/hmss_0", "level0_i/ulp/ii_level1_wire", "level0_i/ulp/memory_subsystem",
        "level0_i/ulp/ulp_ucs", "level0_i/ulp/axi_gpio_null_1", "level0_i/ulp/op_krnl_1"]
THEIRS = ["level0_i/ulp/hmss_0", "level0_i/ulp/ii_level1_wire", "level0_i/ulp/ulp_ucs",
          "level0_i/ulp/GridScan"]
# deeper cells that the old pattern matched
DEEP = ["level0_i/ulp/hmss_0/inst/path_1/interconnect20_1/inst"]


def _resolve(children: list[str], arg: str) -> list[str]:
    cells = set(children) | {f"{c}/inst" for c in children} | set(DEEP)
    stub = f"""
set CELLS {{{' '.join(sorted(cells))}}}
set KIDS {{{' '.join(children)}}}
proc get_cells {{args}} {{
    global CELLS KIDS
    if {{[lsearch $args -hierarchical] >= 0}} {{ return $KIDS }}
    set name [lindex $args end]
    if {{[lsearch -exact $CELLS $name] >= 0}} {{ return [list $name] }}
    return {{}}
}}
proc get_property {{prop obj}} {{ return $obj }}
source {TCL}
puts [join [asp_kernel_scope {{{arg}}}] ,]
"""
    r = subprocess.run([TCLSH], input=stub, capture_output=True, text=True, timeout=30,
                       check=True)
    out = r.stdout.strip()
    return out.split(",") if out else []


needs_tclsh = pytest.mark.skipif(TCLSH is None, reason="tclsh not found")


@needs_tclsh
def test_named_instances_find_both_namings():
    assert _resolve(OURS, "auto:op_krnl_1") == ["level0_i/ulp/op_krnl_1/inst"]
    assert _resolve(THEIRS, "auto:GridScan") == [
        "level0_i/ulp/GridScan/inst"]


@needs_tclsh
def test_a_named_instance_that_is_absent_is_no_guess():
    assert _resolve(THEIRS, "auto:op_krnl_1") == []


@needs_tclsh
def test_the_guess_without_names_takes_a_direct_child_and_no_platform_block():
    # the old pattern's match below hmss_0 is never taken; axi_gpio_null_1 is platform
    assert _resolve(OURS, "auto") == ["level0_i/ulp/op_krnl_1/inst"]
    assert _resolve(THEIRS, "auto") == []  # GridScan is not *_1: no guess


@needs_tclsh
def test_an_explicit_cell_is_used_as_given():
    assert _resolve(THEIRS, "level0_i/ulp/GridScan/inst") == [
        "level0_i/ulp/GridScan/inst"]
    assert _resolve(THEIRS, "level0_i/ulp/nothing/inst") == []


def test_instances_come_from_the_links_metadata(tmp_path):
    b = tmp_path / "build"
    impl = b / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1"
    impl.mkdir(parents=True)
    dcp = impl / "level0_wrapper_routed.dcp"
    dcp.write_bytes(b"x")
    assert fit.kernel_instances(dcp) == ([], None)
    (b / "k.xclbin.info").write_text("Kernel: K\n\nInstance:        K\n   Base Address: 0x0\n")
    assert fit.kernel_instances(dcp) == (["K"], str(b / "k.xclbin.info"))
    xml = b / "_x" / "link" / "int" / "xclbin_orig.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text('<?xml version="1.0"?><project name="op_krnl"><platform><device><core>'
                   '<kernel name="op_krnl"><port name="m"/><instance name="op_krnl_1"/>'
                   '<instance name="op_krnl_2"/></kernel></core></device></platform>'
                   '</project>')
    names, src = fit.kernel_instances(dcp)  # the link's own metadata is nearer: first
    assert names == ["op_krnl_1", "op_krnl_2"] and src == str(xml)


def test_scope_argument():
    assert fit.scope_arg("auto", ["GridScan"]) == "auto:GridScan"
    assert fit.scope_arg("auto", []) == "auto"
    assert fit.scope_arg("op_krnl_1", ["x"]) == "auto:op_krnl_1"
    assert fit.scope_arg("level0_i/ulp/x/inst", []) == "level0_i/ulp/x/inst"


SCOPE = "level0_i/ulp/K/inst"


def _row(slack, ep, net=0.8, logic=0.2, s="SLR1", e="SLR1", group="clk_kernel_00",
         levels=3):
    return f"{slack}\t{group}\t{levels}\t{logic}\t{net}\t{s}\t{e}\t{ep}"


def test_failing_endpoints_by_instance(tmp_path):
    rows = (
        [_row(-0.7, f"{SCOPE}/attn_0/u_core/u_spa/u_dot/acc_reg[{i}]/D", s="SLR0")
         for i in range(6)]
        + [_row(-0.6, f"{SCOPE}/attn_0/u_core/u_spa/u_vacc/gen[{i}].v_reg/D")
           for i in range(3)]
        + [_row(-0.2, f"{SCOPE}/linear_0/x_reg/D", net=0.5, logic=0.5)]
        + [_row(-0.1, "level0_i/ulp/hmss_0/inst/path_1/r_reg/D", group="hbm_aclk")])
    f = tmp_path / "phys_failing.tsv"
    f.write_text("#slack\tgroup\n" + "\n".join(rows) + "\n#read 11 limit 20000\n")
    got = fitparse.failing(f, SCOPE, depth=4)
    assert got["paths"] == 11 and not got["truncated"] and got["worst_ns"] == -0.7
    assert got["groups"] == {"clk_kernel_00": 10, "hbm_aclk": 1}
    by = {(r["depth"], r["name"]): r for r in got["rows"]}
    top = by[(1, "attn_0/u_core/u_spa")]  # a chain of single children is one name
    assert top["endpoints"] == 9 and top["worst_ns"] == -0.7 and top["slr_crossing"] == 6
    assert top["net_share"] == 0.8
    assert by[(2, "u_dot")]["endpoints"] == 6 and by[(2, "u_vacc")]["endpoints"] == 3
    assert by[(1, "linear_0")]["net_share"] == 0.5
    assert by[(1, "outside:level0_i/ulp/hmss_0/inst")]["endpoints"] == 1
    text = "\n".join(fit.render_failing(got))
    assert "Failing setup endpoints by instance: 11" in text and "u_dot" in text


def test_a_truncated_read_says_so(tmp_path):
    f = tmp_path / "phys_failing.tsv"
    f.write_text(_row(-0.1, f"{SCOPE}/a/b_reg/D") + "\n#read 1 limit 1\n")
    got = fitparse.failing(f, SCOPE)
    assert got["truncated"] and "there are more" in fit.render_failing(got)[0]


def test_calibrate_refuses_when_no_kernel_cell_matches(tmp_path, monkeypatch, isolated_slots):
    """The metadata names an instance the checkpoint does not hold: no guess, the
    candidates are listed and --scope is asked for."""
    from agentsparse.hwtools import launch

    impl = tmp_path / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1"
    impl.mkdir(parents=True)
    dcp = impl / "d.dcp"
    dcp.write_bytes(b"x")
    (tmp_path / "x.xclbin.info").write_text("Instance:        Kern\n")
    out = tmp_path / "out"
    seen = {}

    class R:
        output = "AGENTSPARSE_FIT_LINK_NOSCOPE auto:Kern"

        def why(self):
            return ""

    def fake(tcl, args, **kw):
        seen["args"] = args
        (out / "phys_scope_candidates.txt").write_text(
            "level0_i/ulp/hmss_0\nlevel0_i/ulp/other_kernel\n")
        return R()

    monkeypatch.setattr(launch, "vivado", fake)
    monkeypatch.setattr("agentsparse.hwtools.site.tool_path", lambda n: "/bin/true")
    with pytest.raises(fit.FitError) as e:
        fit.calibrate(dcp, out)
    assert seen["args"][2] == "auto:Kern"
    assert "level0_i/ulp/other_kernel" in str(e.value) and "hmss_0" not in str(e.value)
    assert "--scope" in str(e.value)
    assert not (out / "fit_link.json").exists()


def test_the_echoed_tcl_is_not_taken_for_a_marker(tmp_path, monkeypatch, isolated_slots):
    """Vivado echoes the Tcl it sources: the NOSCOPE branch's `puts` line was read as the
    marker on the first real run (the X2 link read in full, then refused)."""
    from agentsparse.hwtools import launch

    impl = tmp_path / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1"
    impl.mkdir(parents=True)
    dcp = impl / "d.dcp"
    dcp.write_bytes(b"x")
    out = tmp_path / "out"

    class R:
        output = ('#     puts "AGENTSPARSE_FIT_LINK_NOSCOPE $scope"\n'
                  "## puts AGENTSPARSE_FIT_LINK_DONE\nAGENTSPARSE_FIT_LINK_DONE\n")

        def why(self):
            return ""

    def fake(tcl, args, **kw):
        (out / "phys_scope.txt").write_text(SCOPE + "\n")
        (out / "phys_regions.tsv").write_text("")
        return R()

    monkeypatch.setattr(launch, "vivado", fake)
    monkeypatch.setattr("agentsparse.hwtools.site.tool_path", lambda n: "/bin/true")
    phys = fit.calibrate(dcp, out, scope="K")
    assert phys["scope"] == SCOPE and phys["scope_from"] == "given"
