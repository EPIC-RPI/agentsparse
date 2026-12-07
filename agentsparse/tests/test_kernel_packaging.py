"""Packaging a harness kernel as a Vitis .xo: the staged IP layout (sources flat, every
header the sources include at the path the include names below one include root), the
refusals, the library cells and packages a kernel brings, and (Vivado) the packaged core
elaborated the way the platform linker synthesises it. The first link of a kernel with
vendored PULP cells failed 13 minutes in on ``cannot open include file
'common_cells/assertions.svh'``; the elaboration check fails the same way in under a
minute."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

from agentsparse.harness import lib
from agentsparse.harness.memory_path.fpga import build
from agentsparse.hwtools.site import load_site, tool_path
from agentsparse.hwtools.slots import vendor_slot

FIXTURE = Path(__file__).parent / "fixtures" / "packaging" / "mp_vendored_probe.sv"
CC = lib.THIRD_PARTY / "common_cells" / "src"


def _prep(tmp_path: Path, sources: list[Path], include_dirs: list[Path]) -> dict:
    return {"sources": [str(s) for s in sources],
            "include_dir": ",".join(str(d) for d in include_dirs)}


def _gen(tmp_path: Path, name: str = "mp_params.svh") -> Path:
    gen = tmp_path / "gen"
    gen.mkdir(exist_ok=True)
    (gen / name).write_text("`define MP_X 1\n")
    return gen


def test_stage_ip_puts_every_included_header_where_its_include_resolves(tmp_path):
    gen = _gen(tmp_path)
    unit = tmp_path / "unit.sv"
    unit.write_text('`include "mp_params.svh"\n// `include "commented.svh"\n'
                    "module unit; endmodule\n")
    srcs = lib.with_library([unit, CC / "spill_register_flushable.sv"])
    staged = build.stage_ip(_prep(tmp_path, srcs, [gen]), tmp_path / "pkg")
    ip = tmp_path / "pkg" / "ip"
    # the vendored include roots come in without the prepare step naming them
    assert (ip / "include" / "common_cells" / "assertions.svh").is_file()
    assert (ip / "include" / "mp_params.svh").is_file()
    assert sorted(staged["headers"]) == ["common_cells/assertions.svh", "mp_params.svh"]
    assert staged["unresolved"] == ["assertions.svh: uvm_macros.svh"]  # under `ifdef UVM
    assert sorted(p.name for p in (ip / "src").iterdir()) == sorted(s.name for s in srcs)
    listed = (tmp_path / "pkg" / "sources.txt").read_text().split()
    assert [Path(p).name for p in listed] == [s.name for s in srcs]  # compile order kept
    assert all(Path(p).is_relative_to(ip) for p in
               (tmp_path / "pkg" / "headers.txt").read_text().split())


def test_stage_ip_takes_a_header_from_the_including_files_directory(tmp_path):
    gen = _gen(tmp_path)
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    (rtl / "local.svh").write_text('`include "mp_params.svh"\n')
    unit = rtl / "unit.sv"
    unit.write_text('`include "local.svh"\nmodule unit; endmodule\n')
    staged = build.stage_ip(_prep(tmp_path, [unit], [gen]), tmp_path / "pkg")
    assert sorted(staged["headers"]) == ["local.svh", "mp_params.svh"]


def test_stage_ip_refusals(tmp_path):
    gen = _gen(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "x.sv").write_text("module x; endmodule\n")
    (b / "x.sv").write_text("module x2; endmodule\n")
    with pytest.raises(ValueError, match="two sources named x.sv"):
        build.stage_ip(_prep(tmp_path, [a / "x.sv", b / "x.sv"], [gen]), tmp_path / "p1")
    # only nested headers: Vivado's synthesis of the core would not search include/
    only = tmp_path / "only.sv"
    only.write_text('`include "common_cells/registers.svh"\nmodule only; endmodule\n')
    with pytest.raises(ValueError, match="only headers in subdirectories"):
        build.stage_ip(_prep(tmp_path, [only], [gen]), tmp_path / "p2")
    # a bare include two staged headers could answer
    sub = tmp_path / "inc" / "sub"
    sub.mkdir(parents=True)
    (sub / "mp_params.svh").write_text("`define MP_Y 1\n")
    amb = tmp_path / "amb.sv"
    amb.write_text('`include "mp_params.svh"\n`include "sub/mp_params.svh"\n'
                   "module amb; endmodule\n")
    with pytest.raises(ValueError, match="ambiguous"):
        build.stage_ip(_prep(tmp_path, [amb], [gen, tmp_path / "inc"]), tmp_path / "p3")


def test_a_package_named_only_in_a_vendored_header_macro_is_brought(tmp_path):
    names = [p.name for p in lib.with_library([FIXTURE])]
    # packages first (compiled before their users), then the design, then the cells
    assert names[:2] == ["axi_pkg.sv", "cf_math_pkg.sv"]
    assert {"lzc.sv", "stream_register.sv", "spill_register_flushable.sv",
            "mp_vendored_probe.sv"} <= set(names)
    plain = tmp_path / "plain.sv"
    plain.write_text('`include "common_cells/registers.svh"\nmodule plain; endmodule\n')
    assert lib.with_library([plain]) == [plain]


def test_memory_path_prepare_brings_the_cells_a_unit_uses(tmp_path):
    prep = build.prepare(tmp_path, units=["mp_passthrough", "mp_vendored_probe"],
                         extra_sources=[FIXTURE])
    names = [Path(s).name for s in prep["sources"]]
    assert names[:2] == ["axi_pkg.sv", "cf_math_pkg.sv"]
    assert {"lzc.sv", "stream_register.sv", "spill_register_flushable.sv"} <= set(names)
    assert set(map(str, lib.VENDOR_INCLUDE_DIRS)) <= set(map(str, build.include_roots(prep)))


def test_check_xo_names_a_missing_header(tmp_path):
    xo = tmp_path / "k.xo"
    with zipfile.ZipFile(xo, "w") as z:
        z.writestr("ip_repo/c/op_krnl/kernel.xml", '<kernel name="k">')
        z.writestr("ip_repo/c/src/a.sv", "")
        z.writestr("ip_repo/c/include/mp_params.svh", "")
    problems = build.check_xo(xo, "k", ["/x/a.sv"], ["mp_params.svh",
                                                     "common_cells/assertions.svh"])
    assert problems == ["header include/common_cells/assertions.svh missing from the .xo"]


# ── Vivado: the packaged core elaborated as the link synthesises it ─────────────────────


def _vivado_ready() -> bool:
    return bool(tool_path("vivado")) and bool(load_site().get("part"))


@pytest.mark.skipif(not _vivado_ready(), reason="Vivado or the site part not configured")
def test_packaged_kernel_with_vendored_cells_elaborates_and_a_flattened_one_does_not(
        tmp_path):
    prep = build.prepare(tmp_path / "b", units=["mp_passthrough", "mp_vendored_probe"],
                         extra_sources=[FIXTURE])
    res = build.package_xo(prep)
    assert res["ok"], res
    assert res["check"]["ok"] and res["check"]["duration_s"] < 600
    assert {"axi/typedef.svh", "common_cells/assertions.svh",
            "common_cells/registers.svh", "mp_params.svh"} <= set(res["headers"])
    # the layout the first failed link had: the vendored header flattened next to the
    # sources, so `include "common_cells/assertions.svh" finds nothing
    bad = tmp_path / "bad.xo"
    with zipfile.ZipFile(prep["xo"]) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            data, name = src.read(item), item.filename
            if name.endswith("include/common_cells/assertions.svh"):
                name = name.replace("include/common_cells/", "src/")
            if name.endswith("component.xml"):
                data = data.replace(b"include/common_cells/assertions.svh",
                                    b"src/assertions.svh")
            dst.writestr(name, data)
    tools = build.vendor_paths()
    with vendor_slot("vivado"):
        out = build.check_ip(bad, prep["name"], tmp_path / "bad_check", part=tools["part"],
                             vivado=tools["vivado"])
    assert not out["ok"]
    assert any("common_cells/assertions.svh" in p for p in out["problems"]), out
    shutil.rmtree(tmp_path / "b" / "kernel_check", ignore_errors=True)
