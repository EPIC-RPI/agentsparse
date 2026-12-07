"""``asp deploy build --set`` of an operator study packages the point it names (before,
``--set D=64 --package-only`` packaged the committed ``D = 128`` header and wrote
``"D": 128`` into ``build.json``, with no message).

A throwaway operator study whose unit ``rdr`` (``op_rd_probe``'s RTL under another name)
reads ``RDR_W`` from the study's generated ``params.svh``. The expected values come from
the request (``--set RDR_W=9``) and from the study's ``model/config.py``, never from the
code that packages."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsparse.flow import params as flow_params
from agentsparse.harness.operator.model import config as op_config

RTL = Path(__file__).parents[1] / "agentsparse" / "harness" / "operator" / "rtl"

DESC = '''"""rdr: op_rd_probe's reader under another name."""
from agentsparse.harness.operator.model.rd_probe import rd_probe  # noqa: F401

SIGNATURE = {"unit": "rdr",
             "golden": "agentsparse.harness.operator.model.rd_probe:rd_probe",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                           "shape": ["frames", 32], "layout": "row"},
                          {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                           "shape": ["n"], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", 32],
                     "layout": "row"}}


def cfg_user(params):
    return 0
'''

CONFIG = '''"""study s"""
PARAMS = {"RDR_W": 7, "RDR_X": 0, "TWICE": 14, "G": 1}
PER_CALL = ("G",)


def derive(p):
    return {"TWICE": 2 * p["RDR_W"]}


from agentsparse.flow.params import finalize

finalize(globals())
'''


def _study(tmp: Path) -> Path:
    root = tmp / "s"
    gen = root / "hw" / "rtl" / "gen"
    gen.mkdir(parents=True)
    (root / "model").mkdir()
    (root / "results").mkdir()
    op_config.emit(gen)
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "model" / "rdr.py").write_text(DESC)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "rdr"\n\n'
        '[harness]\nname = "operator"\nbaseline = "none"\nunit = "rdr"\n')
    # the committed header: config.py's base values as `asp regress --regen` renders them
    (gen / "params.svh").write_text(flow_params.render(
        "rtl", {"RDR_W": 7, "RDR_X": 0, "TWICE": 14, "G": 1}))
    src = (RTL / "op_rd_probe.sv").read_text().replace("op_rd_probe", "rdr")
    src = src.replace('`include "op_params.svh"\n',
                      '`include "op_params.svh"\n`include "params.svh"\n', 1)
    src = src.replace("module rdr (", "/* verilator lint_off UNUSEDPARAM */\n"
                      "localparam int RdrCheck = `RDR_W + `TWICE;\n"
                      "/* verilator lint_on UNUSEDPARAM */\nmodule rdr (", 1)
    (root / "hw" / "rtl" / "rdr.sv").write_text(src)
    return root


def _ns(*sets: str) -> SimpleNamespace:
    return SimpleNamespace(set=list(sets) or None, no_dense_small=True)


def _packaged_defines(bdir: Path) -> dict[str, str]:
    """``params.svh`` as the packaged kernel's include path resolves it: the first
    directory of build.json's ``include_dir`` that holds one."""
    doc = json.loads((bdir / "build.json").read_text())
    for d in doc["include_dir"].split(","):
        f = Path(d) / "params.svh"
        if f.is_file():
            return dict(re.findall(r"^`define[ \t]+(\w+)[ \t]+(\S+)", f.read_text(), re.M))
    raise AssertionError("no params.svh on the packaged include path")


@pytest.fixture(autouse=True)
def _no_env_params(monkeypatch):
    monkeypatch.delenv("ASP_PARAMS", raising=False)


def test_set_reaches_the_packaged_header_and_build_json(tmp_path):
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    bdir = tmp_path / "k"
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    got = _packaged_defines(bdir)
    assert got["RDR_W"] == "9"
    assert got["TWICE"] == "18"  # the derived value follows the point (config.derive)
    doc = json.loads((bdir / "build.json").read_text())
    assert doc["unit_params"]["rdr"]["RDR_W"] == 9
    assert doc["unit_params"]["rdr"]["TWICE"] == 18
    assert doc["study_params"] == {"RDR_W": 9}
    assert doc["point"] == "RDR_W-9"


def test_no_set_packages_the_committed_point(tmp_path):
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    op_cli.prepare_kernel(_ns(), root, tmp_path / "k")
    assert _packaged_defines(tmp_path / "k")["RDR_W"] == "7"
    doc = json.loads((tmp_path / "k" / "build.json").read_text())
    assert doc["unit_params"]["rdr"]["RDR_W"] == 7
    assert "study_params" not in doc and doc.get("point", "default") == "default"


def test_asp_params_reaches_the_packaged_header(tmp_path, monkeypatch):
    """``ASP_PARAMS`` names a point as ``--set`` does: before, build.json said 9 (the
    unit's defaults include ASP_PARAMS) while the committed header with 7 was packaged."""
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    monkeypatch.setenv("ASP_PARAMS", json.dumps({"RDR_W": 9}))
    op_cli.prepare_kernel(_ns(), root, tmp_path / "k")
    assert _packaged_defines(tmp_path / "k")["RDR_W"] == "9"
    doc = json.loads((tmp_path / "k" / "build.json").read_text())
    assert doc["unit_params"]["rdr"]["RDR_W"] == 9
    assert doc["study_params"] == {"RDR_W": 9} and doc["point"] == "RDR_W-9"


def test_a_point_with_units_of_several_studies_is_refused(tmp_path):
    """One include path for two studies' headers cannot be checked against one point."""
    import shutil

    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    other = tmp_path / "t"
    shutil.copytree(root, other)
    for f in (other / "hw" / "rtl" / "rdr.sv", other / "model" / "rdr.py", other / "study.toml"):
        f.write_text(f.read_text().replace("rdr", "rdq").replace('name = "s"', 'name = "t"'))
    (other / "hw" / "rtl" / "rdr.sv").rename(other / "hw" / "rtl" / "rdq.sv")
    (other / "model" / "rdr.py").rename(other / "model" / "rdq.py")
    ns = SimpleNamespace(set=["RDR_W=9"], no_dense_small=True, unit=["rdr", f"{other}::rdq"])
    with pytest.raises(SystemExit, match="several studies' units: not supported"):
        op_cli.prepare_kernel(ns, root, tmp_path / "k")


def test_unknown_or_per_call_set_is_refused(tmp_path):
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    with pytest.raises(SystemExit, match="NOPE"):
        op_cli.prepare_kernel(_ns("NOPE=1"), root, tmp_path / "k")
    with pytest.raises(SystemExit, match="per call"):  # a call carries G: no build point
        op_cli.prepare_kernel(_ns("G=2"), root, tmp_path / "k2")


def test_stale_committed_header_is_an_error(tmp_path):
    """The packaged header must hold the build's point: a committed header that does not
    (edited by hand, or stale against config.py) stops the build, naming the values."""
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    hdr = root / "hw" / "rtl" / "gen" / "params.svh"
    hdr.write_text(hdr.read_text().replace("`define RDR_W 7", "`define RDR_W 5"))
    with pytest.raises(SystemExit, match=r"RDR_W.*5.*7"):
        op_cli.prepare_kernel(_ns(), root, tmp_path / "k")


def test_harness_parameter_set_reaches_the_shell(tmp_path):
    """A harness parameter (the operator slot's) given to --set goes to the shell's
    generated headers, as the memory-path harness's deploy build does."""
    from agentsparse.harness.operator import cli as op_cli

    want = 250
    assert op_config.PARAMS["CLK_MHZ"] != want  # the test can tell
    doc = op_cli.prepare_kernel(_ns(f"CLK_MHZ={want}"), None, tmp_path / "k")
    assert doc["params"]["CLK_MHZ"] == want
    assert json.loads((tmp_path / "k" / "build.json").read_text())["clk_mhz"] == want
    doc = op_cli.prepare_kernel(_ns(f"CLK_MHZ={want}"), _study(tmp_path), tmp_path / "k2")
    assert doc["params"]["CLK_MHZ"] == want


def test_fit_record_of_a_packaged_kernel_names_its_point(tmp_path):
    """``asp fit --kernel DIR``: the record carries the package's point (build.json), not
    the study's base values (a fit record once named D = 128 for whatever was packaged)."""
    from agentsparse.flow import fitcli
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    bdir = tmp_path / "k"
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    assert fitcli.package_point(bdir) == {"RDR_W": 9}
    assert fitcli.package_point(tmp_path / "nothing") == {}
    res = {"verdict": {"call": "fits", "routed": True, "wns_ns": 0.1, "clock_mhz": 300.0},
           "workdir": str(tmp_path / "fitwork"), "top": "op_krnl", "kernel_from": str(bdir),
           "region": "unconfined", "uncertainty_ns": 0.0, "stage": "done", "clk_mhz": 300.0,
           "study_params": fitcli.package_point(bdir)}
    written = fitcli.record(root, res)
    assert written["params"]["RDR_W"] == 9 and written["params"]["TWICE"] == 18


def test_a_shadowed_header_differing_in_its_first_macro_is_refused(tmp_path):
    """``merge_headers`` compares a shadowed copy's macros: the first one after a bare
    include guard was hidden (``\\s+`` crossed the line end), so a stale copy of a header
    differing only there went into the package unnoticed."""
    from agentsparse.harness.operator.fpga import build

    a, b = tmp_path / "a", tmp_path / "b"
    for d, v in ((a, 7), (b, 5)):
        d.mkdir()
        (d / "params.svh").write_text(f"`ifndef PARAMS_SVH\n`define PARAMS_SVH\n"
                                      f"`define RDR_W {v}\n`endif\n")
    src = tmp_path / "u.sv"
    src.write_text("localparam int X = `RDR_W;\n")
    with pytest.raises(ValueError, match="RDR_W"):
        (tmp_path / "out").mkdir()
        build.merge_headers(tmp_path / "out", a, [b], [src])


def test_fit_of_a_packaged_kernel_rereads_the_packaged_header(tmp_path):
    """``asp fit --kernel``: the point comes from build.json and is checked against the
    staged header itself (kernel_pkg/ip/include), so a package whose header holds another
    point than its build.json says is refused, not recorded under the claimed point."""
    from agentsparse.flow import fit, fitcli
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    bdir = tmp_path / "k"
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    assert fitcli.package_point(bdir, root) == {"RDR_W": 9}
    staged = bdir / "kernel_pkg" / "ip" / "include"
    staged.mkdir(parents=True)
    hdr = flow_params.render("rtl", {"RDR_W": 7, "RDR_X": 0, "TWICE": 14, "G": 1})
    (staged / "params.svh").write_text(hdr)  # the staged copy holds the base point
    with pytest.raises(fit.FitError, match=r"RDR_W 7 \(the point: 9\)"):
        fitcli.package_point(bdir, root)
    (staged / "params.svh").write_text(hdr.replace("RDR_W 7", "RDR_W 9").replace(
        "TWICE 14", "TWICE 18"))
    assert fitcli.package_point(bdir, root) == {"RDR_W": 9}


def _packaged(bdir: Path, name: str) -> str:
    doc = json.loads((bdir / "build.json").read_text())
    for d in doc["include_dir"].split(","):
        if (Path(d) / name).is_file():
            return (Path(d) / name).read_text()
    raise AssertionError(f"no {name} on the packaged include path")


def _with_table(tmp_path: Path, depends: str | None) -> Path:
    """The study with a second generated header (a table its own script writes from its
    parameters), and optionally its study.toml [gen] depends declaration."""
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text("`define TBL 8'h07\n")
    if depends is not None:
        with open(root / "study.toml", "a") as f:
            f.write(f'\n[gen]\ndepends = {{ "tbl.svh" = {depends} }}\n')
    return root


def test_an_undeclared_generated_header_refuses_a_non_base_point(tmp_path):
    """--set EXP_F=7 packaged params.svh at 7 beside a ROM table generated at 6: a study
    header asp does not render is refused at another point unless declared."""
    from agentsparse.harness.operator import cli as op_cli

    root = _with_table(tmp_path, None)
    with pytest.raises(SystemExit, match=r"tbl\.svh is generated by the study.*\[gen\] depends"):
        op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")
    op_cli.prepare_kernel(_ns(), root, tmp_path / "k0")  # the base point needs nothing
    assert _packaged(tmp_path / "k0", "tbl.svh") == "`define TBL 8'h07\n"


def test_a_declared_header_is_refused_only_when_its_parameters_move(tmp_path):
    from agentsparse.harness.operator import cli as op_cli

    root = _with_table(tmp_path, '["RDR_X"]')
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")  # RDR_X unchanged: fine
    with pytest.raises(SystemExit, match=r"tbl\.svh depends on RDR_X, which this point "
                                         r"changes \(0 -> 1\).*regenerate"):
        op_cli.prepare_kernel(_ns("RDR_X=1"), root, tmp_path / "k2")
    independent = _with_table(tmp_path / "i", "[]")
    op_cli.prepare_kernel(_ns("RDR_X=1"), independent, tmp_path / "k3")


def test_a_rebuild_into_the_same_directory_packages_the_current_header(tmp_path):
    """Before: the point's header directory kept the copy of the first build (copied only
    when absent), so a changed committed table was not packaged again."""
    from agentsparse.harness.operator import cli as op_cli

    root = _with_table(tmp_path, "[]")
    bdir = tmp_path / "k"
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    assert _packaged(bdir, "tbl.svh") == "`define TBL 8'h07\n"
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text("`define TBL 8'h09\n")
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    assert _packaged(bdir, "tbl.svh") == "`define TBL 8'h09\n"


def test_derived_double_and_malformed_names_are_refused(tmp_path, monkeypatch):
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    with pytest.raises(SystemExit, match=r"TWICE.*computed by derive\(\)"):
        op_cli.prepare_kernel(_ns("TWICE=3"), root, tmp_path / "k")  # 2 * RDR_W
    monkeypatch.setenv("ASP_PARAMS", json.dumps({"TWICE": 3}))
    with pytest.raises(SystemExit, match=r"TWICE.*computed by derive\(\)"):
        op_cli.prepare_kernel(_ns(), root, tmp_path / "k")
    monkeypatch.setenv("ASP_PARAMS", "{not json")
    with pytest.raises(SystemExit, match="ASP_PARAMS is not valid JSON"):
        op_cli.prepare_kernel(_ns(), root, tmp_path / "k")
    monkeypatch.delenv("ASP_PARAMS")
    cfg = root / "model" / "config.py"
    cfg.write_text(cfg.read_text().replace('"G": 1}', '"G": 1, "CLK_MHZ": 300}'))
    with pytest.raises(SystemExit, match=r"CLK_MHZ.*both an operator slot parameter and a "
                                         "study parameter"):
        op_cli.prepare_kernel(_ns("CLK_MHZ=250"), root, tmp_path / "k")


def test_a_package_names_its_point_whatever_asp_params_says(tmp_path, monkeypatch):
    """asp fit --kernel of a base package with ASP_PARAMS set recorded the environment's
    point; the package names its own, and the record carries the package's identity."""
    from agentsparse.flow import fitcli
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    bdir = tmp_path / "k"
    op_cli.prepare_kernel(_ns(), root, bdir)  # the base point
    monkeypatch.setenv("ASP_PARAMS", json.dumps({"RDR_W": 5}))
    assert fitcli.package_point(bdir, root) == {}
    doc = json.loads((bdir / "build.json").read_text())
    res = {"verdict": {"call": "fits", "routed": True, "wns_ns": 0.1, "clock_mhz": 300.0},
           "workdir": str(tmp_path / "fw"), "top": "op_krnl", "kernel_from": str(bdir),
           "region": "unconfined", "uncertainty_ns": 0.0, "stage": "done", "clk_mhz": 300.0,
           "study_params": {}, "package": {"build_id": doc["build_id"],
                                           "studies": fitcli.package_studies(doc)}}
    written = fitcli.record(root, res)
    assert written["params"]["RDR_W"] == 7  # the package's, not ASP_PARAMS' 5
    assert written["tools"]["fit_package"] == doc["build_id"]


def test_gen_depends_is_validated(tmp_path):
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text("`define TBL 1\n")
    toml = (root / "study.toml").read_text()
    for bad, msg in (('"tbl.svh" = "RDR_X"', r"must be a list of parameter names"),
                     ('"tbl.svh" = [1]', r"must be a list of parameter names")):
        (root / "study.toml").write_text(toml + f"\n[gen]\ndepends = {{ {bad} }}\n")
        with pytest.raises(flow_params.ParamError, match=msg):
            flow_params.gen_depends(root)
    (root / "study.toml").write_text(toml + '\n[gen]\ndepends = ["tbl.svh"]\n')
    with pytest.raises(flow_params.ParamError, match="must be a table"):
        flow_params.gen_depends(root)
    (root / "study.toml").write_text(toml + '\n[gen]\ndepends = { "tbl.svh" = ["NOPE"] }\n')
    with pytest.raises(flow_params.ParamError, match=r"does not define: \['NOPE'\]"):
        flow_params.gen_depends(root)
    (root / "study.toml").write_text(toml + '\n[gen]\ndepends = { "tbl.svh" = [] }\n')
    assert flow_params.gen_depends(root) == {"tbl.svh": []}
    (root / "study.toml").write_text(toml)
    assert flow_params.gen_depends(root) is None


def test_headers_in_subdirectories_and_passed_from_outside_are_checked(tmp_path):
    root = _study(tmp_path)
    sub = root / "hw" / "rtl" / "gen" / "rom"
    sub.mkdir()
    (sub / "x.svh").write_text("`define X 1\n")
    at9 = flow_params.effective(root, {"RDR_W": 9})
    got = flow_params.gen_header_check(root, at9)
    assert len(got) == 1 and got[0].startswith("hw/rtl/gen/rom/x.svh is generated by the study")
    assert flow_params.gen_header_check(root, flow_params.base(root)) == []
    # a header outside gen/ with a generator's marker, passed by the caller
    other = root / "hw" / "rtl" / "tables.svh"
    other.write_text("// GENERATED by model/gen.py; do not edit\n`define T 3\n")
    plain = root / "hw" / "rtl" / "hand.svh"
    plain.write_text("// written by hand\n`define H 1\n")
    assert flow_params.generated_header(other) and not flow_params.generated_header(plain)
    assert flow_params.gen_header_problem(root, at9, other).startswith(
        "hw/rtl/tables.svh is generated by the study")
    with open(root / "study.toml", "a") as f:
        f.write('\n[gen]\ndepends = { "rom/x.svh" = ["RDR_W"], "hw/rtl/tables.svh" = [] }\n')
    assert "rom/x.svh depends on RDR_W, which this point changes (7 -> 9)" in \
        flow_params.gen_header_problem(root, at9, "rom/x.svh")
    assert flow_params.gen_header_problem(root, at9, other) == ""



def test_gen_depends_keys_name_exactly_one_header(tmp_path):
    """One key rule (deploy build and export): a path relative to hw/rtl/gen or to the
    study root; a bare file name only when one generated header has it."""
    root = _study(tmp_path)
    gen = root / "hw" / "rtl" / "gen"
    (gen / "rom").mkdir()
    (gen / "rom" / "x.svh").write_text("`define X 1\n")
    (gen / "dims.svh").write_text("`define DIMS 1\n")
    toml = (root / "study.toml").read_text()
    at9 = flow_params.effective(root, {"RDR_W": 9})

    def answer(key):
        (root / "study.toml").write_text(toml + f'\n[gen]\ndepends = {{ "{key}" = [] }}\n')
        return flow_params.gen_header_problem(root, at9, gen / "rom" / "x.svh")

    for key in ("rom/x.svh", "hw/rtl/gen/rom/x.svh", "x.svh"):  # three ways to name it
        assert answer(key) == "", key
    (gen / "b").mkdir()
    (gen / "b" / "x.svh").write_text("`define X2 1\n")  # now two generated x.svh
    with pytest.raises(flow_params.ParamError, match=r"'x.svh' is ambiguous: it names 2 "
                                                     r"generated headers.*b/x.svh.*rom/x.svh"):
        answer("x.svh")
    assert answer("rom/x.svh") == ""
    (gen / "x.svh").write_text("`define X3 1\n")  # a path relative to gen wins: gen/x.svh
    assert answer("x.svh").startswith("hw/rtl/gen/rom/x.svh is generated by the study")
    with pytest.raises(flow_params.ParamError, match=r"'nope.svh' names no generated header"):
        answer("nope.svh")


def test_a_marked_header_outside_gen_the_unit_includes_is_checked(tmp_path):
    """Before: deploy build checked hw/rtl/gen only; export also checks a header elsewhere
    whose first lines mark it generated. The unit's RTL including one is refused at a point
    unless declared."""
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    (root / "hw" / "rtl" / "tables.svh").write_text("// GENERATED by model/gen.py\n"
                                                    "`define TAB 3\n")
    src = root / "hw" / "rtl" / "rdr.sv"
    src.write_text(src.read_text().replace('`include "params.svh"\n',
                                           '`include "params.svh"\n`include "tables.svh"\n', 1))
    with pytest.raises(SystemExit, match=r"hw/rtl/tables.svh is generated by the study"):
        op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")
    with open(root / "study.toml", "a") as f:
        f.write('\n[gen]\ndepends = { "hw/rtl/tables.svh" = [] }\n')
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")


# The same declarations and headers through deploy build's check and export's: the same
# answer (ok, refused, or an error), one rule.
PARITY = [
    ("dims.svh", '{ "dims.svh" = [] }'),
    ("dims.svh", '{ "hw/rtl/gen/dims.svh" = [] }'),
    ("rom/x.svh", '{ "rom/x.svh" = [] }'),
    ("rom/x.svh", '{ "x.svh" = [] }'),
    ("rom/x.svh", '{ "hw/rtl/gen/rom/x.svh" = [] }'),
    ("dims.svh", '{ "dims.svh" = ["TWICE"] }'),
    ("dims.svh", '{ "dims.svh" = ["G"] }'),
    ("dims.svh", '{ "dims.svh" = ["RDR_W"] }'),
    ("dims.svh", '{ "dims.svh" = "RDR_W" }'),
    ("dims.svh", '[]'),
    ("dims.svh", '{ "dims.svh" = ["NOPE"] }'),
    ("dims.svh", '{ "nope.svh" = [] }'),
    ("dims.svh", None),
]


@pytest.mark.parametrize("header, decl", PARITY)
def test_deploy_build_and_export_give_the_same_answer(tmp_path, header, decl):
    from agentsparse.export import vouch
    from agentsparse.export.rtl import ExportError

    root = _study(tmp_path)
    gen = root / "hw" / "rtl" / "gen"
    (gen / "rom").mkdir()
    for h in ("dims.svh", "rom/x.svh"):
        (gen / h).write_text("// GENERATED\n")
    if decl is not None:
        with open(root / "study.toml", "a") as f:
            f.write(f"\n[gen]\ndepends = {decl}\n")
    values = flow_params.effective(root, {"RDR_W": 9}, use_env=False)

    def deploy():
        try:
            bad = [x for x in flow_params.gen_header_check(root, values) if
                   x.startswith(f"hw/rtl/gen/{header} ")]
            return "refused" if bad else "ok"
        except flow_params.ParamError:
            return "error"

    def export():
        try:
            return "refused" if vouch.point_generated_problem(root, values, gen / header) \
                else "ok"
        except ExportError:
            return "error"

    assert deploy() == export()


def test_a_package_built_on_declarations_names_them(tmp_path):
    """The declaration is trusted, not cross-checked: what the point was let through on is
    in build.json for a reader."""
    from agentsparse.harness.operator import cli as op_cli

    root = _with_table(tmp_path, "[]")
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")
    doc = json.loads((tmp_path / "k" / "build.json").read_text())
    assert doc["gen_declared"] == {"tbl.svh": []}
    op_cli.prepare_kernel(_ns(), root, tmp_path / "k0")  # the base point relies on nothing
    assert "gen_declared" not in json.loads((tmp_path / "k0" / "build.json").read_text())


# ── generated headers in the build copy ────────────────────────────────────────────────


def _marked_table(tmp_path: Path, depends: str | None) -> Path:
    """The study with a generated table under hw/rtl/gen carrying the usual marker, which
    the unit's RTL includes."""
    root = _with_table(tmp_path, depends)
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text("// GENERATED by model/gen.py\n"
                                                         "`define TBL 8'h07\n")
    src = root / "hw" / "rtl" / "rdr.sv"
    src.write_text(src.read_text().replace('`include "params.svh"\n',
                                           '`include "params.svh"\n`include "tbl.svh"\n', 1))
    return root


def test_the_default_build_directory_inside_the_study_is_no_header_of_its_own(tmp_path):
    """With the build directory inside the study (the default, build_root), the copies
    of the gen headers in <bdir>/study_gen were taken for marked headers outside gen, and a
    declared table was refused under its copy's path."""
    from agentsparse.harness.operator import cli as op_cli
    from agentsparse.study import build_root

    root = _marked_table(tmp_path, "[]")
    bdir = build_root(root) / "deploy" / "k"
    assert bdir.is_relative_to(root)  # the real default layout
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, bdir)
    assert "TBL 8'h07" in _packaged(bdir, "tbl.svh")
    fitdir = build_root(root) / "fit" / "kernel"  # asp fit's own default
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, fitdir)


def test_two_keys_naming_one_header_are_refused(tmp_path):
    """{ "x.svh" = [], "rom/x.svh" = ["RDR_W"] } named one header twice and the first
    key in the file decided."""
    root = _study(tmp_path)
    gen = root / "hw" / "rtl" / "gen"
    (gen / "rom").mkdir()
    (gen / "rom" / "x.svh").write_text("`define X 1\n")
    toml = (root / "study.toml").read_text()
    for decl in ('{ "x.svh" = [], "rom/x.svh" = ["RDR_W"] }',
                 '{ "rom/x.svh" = ["RDR_W"], "hw/rtl/gen/rom/x.svh" = [] }'):
        (root / "study.toml").write_text(toml + f"\n[gen]\ndepends = {decl}\n")
        with pytest.raises(flow_params.ParamError, match="name one header"):
            flow_params.gen_depends(root)


def test_a_broken_declaration_is_a_plain_refusal_at_the_base_point(tmp_path):
    """A broken key escaped deploy build (and the fit gate) as a raw ParamError."""
    from agentsparse.harness import cli as hcli
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    with open(root / "study.toml", "a") as f:
        f.write('\n[gen]\ndepends = { "nope.svh" = [] }\n')
    with pytest.raises(flow_params.ParamError, match="names no generated header"):
        flow_params.gen_depends(root)  # the key loop itself (M7)
    with pytest.raises(flow_params.ParamError):
        flow_params.gen_header_check(root, flow_params.base(root))  # base point too (M8)
    with pytest.raises(SystemExit, match="asp deploy build: .*'nope.svh' names no generated"):
        op_cli.prepare_kernel(_ns(), root, tmp_path / "k")
    with pytest.raises(SystemExit, match="'nope.svh' names no generated"):
        hcli.fit_gate(root, SimpleNamespace(no_fit_check=False, package_only=False,
                                            unit=None, set=None))


def test_a_key_names_a_generated_header_only(tmp_path):
    """A key naming a slot header, a plain hand-written file or study.toml was taken."""
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "plain.svh").write_text("// by hand\n`define P 1\n")
    toml = (root / "study.toml").read_text()
    for key in ("params.svh", "op_params.svh", "hw/rtl/plain.svh", "study.toml"):
        (root / "study.toml").write_text(toml + f'\n[gen]\ndepends = {{ "{key}" = [] }}\n')
        with pytest.raises(flow_params.ParamError, match="names no generated header"):
            flow_params.gen_depends(root)


def test_an_ambiguous_key_says_so_and_offers_no_slot_header(tmp_path):
    """Two exact matches were reported as "names no generated header", and the
    candidates offered the slot headers."""
    root = _study(tmp_path)
    gen = root / "hw" / "rtl" / "gen"
    (gen / "hw").mkdir()
    (gen / "hw" / "q.svh").write_text("`define Q 1\n")  # gen-relative "hw/q.svh"
    (root / "hw" / "q.svh").write_text("// GENERATED\n`define Q 2\n")  # root-relative too
    toml = (root / "study.toml").read_text()
    (root / "study.toml").write_text(toml + '\n[gen]\ndepends = { "hw/q.svh" = [] }\n')
    with pytest.raises(flow_params.ParamError, match="is ambiguous: it names 2 generated"):
        flow_params.gen_depends(root)
    (root / "study.toml").write_text(toml + '\n[gen]\ndepends = { "nope.svh" = [] }\n')
    with pytest.raises(flow_params.ParamError) as err:
        flow_params.gen_depends(root)
    for slot in ("params.svh'", "op_params.svh", "mp_params.svh", "op_wr_params.svh"):
        assert slot not in str(err.value)


def test_an_unmarked_header_outside_gen_is_the_studys_own_source(tmp_path):
    """M10: only a header marked generated is checked outside hw/rtl/gen; a hand-written
    one the unit includes goes into a build at any point."""
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path)
    (root / "hw" / "rtl" / "hand.svh").write_text("// written by hand\n`define H 1\n")
    src = root / "hw" / "rtl" / "rdr.sv"
    src.write_text(src.read_text().replace('`include "params.svh"\n',
                                           '`include "params.svh"\n`include "hand.svh"\n', 1))
    op_cli.prepare_kernel(_ns("RDR_W=9"), root, tmp_path / "k")


# the two commands on one study, each finding its headers its own way (deploy: every
# header under hw/rtl/gen plus the marked ones the unit includes; export: what its closure
# reads), with a table included from gen/ and a marked table included from outside it. An
# unused header under gen/ is left out: deploy packages it (it checks it), export ships only
# the closure (it does not), a difference by design.
WHOLE = [
    (None, "refused"),
    ('{ "tbl.svh" = [], "hw/rtl/tables.svh" = [] }', "ok"),
    ('{ "tbl.svh" = [], "tables.svh" = [] }', "ok"),
    ('{ "hw/rtl/tables.svh" = [] }', "refused"),
    ('{ "tbl.svh" = [] }', "refused"),
    ('{ "tbl.svh" = [], "hw/rtl/tables.svh" = ["RDR_W"] }', "refused"),
    ('{ "tbl.svh" = ["RDR_W"], "hw/rtl/tables.svh" = [] }', "refused"),
    ('{ "tbl.svh" = [], "hw/rtl/tables.svh" = ["RDR_X"] }', "ok"),
    ('{ "tbl.svh" = [], "nope.svh" = [] }', "error"),
]


@pytest.mark.skipif(not __import__("shutil").which("verilator"), reason="verilator absent")
@pytest.mark.parametrize("decl, want", WHOLE)
def test_deploy_build_and_export_agree_on_a_whole_study(tmp_path, decl, want):
    from agentsparse.export import rtl as export
    from agentsparse.harness.operator import cli as op_cli
    from agentsparse.study import build_root

    root = _marked_table(tmp_path, None)
    (root / "hw" / "rtl" / "tables.svh").write_text("// GENERATED by model/gen.py\n"
                                                    "`define TAB 3\n")
    src = root / "hw" / "rtl" / "rdr.sv"
    src.write_text(src.read_text().replace('`include "tbl.svh"\n',
                                           '`include "tbl.svh"\n`include "tables.svh"\n', 1))
    if decl is not None:
        with open(root / "study.toml", "a") as f:
            f.write(f"\n[gen]\ndepends = {decl}\n")

    def deploy():
        try:
            op_cli.prepare_kernel(_ns("RDR_W=9"), root, build_root(root) / "deploy" / "k")
            return "ok"
        except SystemExit as exc:
            return "error" if "names no generated header" in str(exc) else "refused"

    def exported():
        try:
            export.export_rtl(f"{root}::rdr", tmp_path / "o", params={"RDR_W": 9})
            return "ok"
        except export.ExportError as exc:
            return "error" if "names no generated header" in str(exc) else "refused"

    assert (deploy(), exported()) == (want, want)
