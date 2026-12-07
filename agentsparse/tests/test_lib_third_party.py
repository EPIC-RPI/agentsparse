"""The vendored cells in our flows (PULP; fable5_llm's three arithmetic cells): each
adopted cell simulated in the library's
cocotb launcher (Verilator -Wall with the vendored-file waivers) at two parameter points
with random gaps and stalls, through a thin flat-port fixture (``tb/third_party/rtl/``).
The first point of each cell is in the merge tier, the second nightly. The pin of the
vendored files is checked offline here; ``python -m agentsparse.harness.lib.vendor verify
--fetch`` checks it against upstream (network)."""

import json

import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run, vendor

AVAILABLE, WHY = cocotb_run.available()
TB = lib.TB_DIR / "third_party"

ROMS = "lib:third_party/fable5_llm/rtl/roms/"
# (cell, merge-tier point, nightly point)
POINTS = [
    ("spill_register", {"W": 8}, {"W": 64}),
    ("stream_register", {"W": 8}, {"W": 61}),
    ("fall_through_register", {"W": 8}, {"W": 64}),
    ("fifo_v3", {"W": 8, "DEPTH": 4}, {"W": 32, "DEPTH": 6, "FALL_THROUGH": 1}),
    ("stream_fifo", {"W": 8, "DEPTH": 4}, {"W": 32, "DEPTH": 5, "FALL_THROUGH": 1}),
    ("rr_arb_tree", {"N": 4, "W": 8}, {"N": 5, "W": 16, "FAIR": 0}),
    ("stream_arbiter", {"N": 3, "W": 8}, {"N": 8, "W": 32}),
    ("lzc", {"WIDTH": 8}, {"WIDTH": 37, "MODE": 1}),
    ("popcount", {"WIDTH": 8}, {"WIDTH": 77}),
    ("counter", {"WIDTH": 4}, {"WIDTH": 13, "STICKY": 1}),
    ("stream_fork", {"N": 2}, {"N": 5, "W": 16}),
    ("stream_join", {"N": 2}, {"N": 4, "W": 16}),
    ("cdc_fifo_gray", {"W": 8}, {"W": 32, "LOG_DEPTH": 3, "SYNC_STAGES": 3, "DST_NS": 6}),
    ("sync", {"STAGES": 2}, {"STAGES": 3}),
    ("axi_cut", {"DW": 64}, {"DW": 512, "IW": 6}),
    ("axi_burst_splitter", {"DW": 64}, {"DW": 32, "IW": 2}),
    ("axi_dw_converter", {"SDW": 64, "MDW": 256}, {"SDW": 512, "MDW": 64}),
    ("axi_lite_regs", {"DW": 32, "NB": 8}, {"DW": 64, "NB": 24, "RO": 0x80FF}),
    # merge: the operator kernel's configuration (op_seq_xbar.sv: 12-bit addresses, 32-bit
    # data, NO_LATENCY, one transaction in flight); nightly: cuts on every channel, four
    ("axi_lite_xbar", {"DW": 32, "CUT": 0, "MAX_TRANS": 1},
     {"DW": 64, "AW": 16, "BASE": 0x4000, "LIMIT": 0x8000, "CUT": 1, "MAX_TRANS": 4}),
    # fable5_llm (MIT): ROM_FILE is a library file (lib.param_value); N random inputs
    ("fx_recip", {"ROM_FILE": ROMS + "recip_rom.hex", "N": 1500},
     {"ROM_FILE": ROMS + "recip_rom.hex", "N": 50000}),
    ("fx_rsqrt", {"ROM_FILE": ROMS + "rsqrt_rom.hex", "N": 1500},
     {"ROM_FILE": ROMS + "rsqrt_rom.hex", "N": 50000}),
    # every input of the table range (and beyond each end); nightly every 21-bit input
    ("fx_silu", {"ROM_FILE": ROMS + "sigmoid_pair_rom.hex"},
     {"ROM_FILE": ROMS + "sigmoid_pair_rom.hex", "RANGE": "full", "IDLE": 0.05}),
]
# Testbench-only parameters (not module parameters of the fixture).
TB_ONLY = {"DST_NS"}
# bench-only parameters of one cell (N is a fixture parameter of the arbiters)
TB_ONLY_OF = {"fx_recip": {"N"}, "fx_rsqrt": {"N"}, "fx_silu": {"RANGE", "IDLE"}}


def run_cell(cell: str, params: dict, build_dir) -> dict:
    top = f"tbw_{cell}"
    sources = lib.with_library([TB / "rtl" / f"{top}.sv"])
    return cocotb_run.run(top=top, sources=sources, test_module=f"test_{cell}",
                          test_dir=TB, build_dir=build_dir, include_dirs=[TB / "rtl"],
                          parameters={k: lib.param_value(v) for k, v in params.items()
                                      if k not in TB_ONLY | TB_ONLY_OF.get(cell, set())},
                          env={"ASP_TB_PARAMS": json.dumps(params)})


def _ok(r):
    assert r["ok"], r.get("error") or r.get("log_tail") or r


def test_vendored_files_match_the_pin():
    assert vendor.verify_local() == []


def test_closure_orders_packages_first_and_dependencies_before_users():
    srcs = lib.with_library([TB / "rtl" / "tbw_axi_burst_splitter.sv"])
    names = [p.stem for p in srcs]
    assert names[:2] == ["cf_math_pkg", "axi_pkg"] or names[:2] == ["axi_pkg", "cf_math_pkg"]
    assert names.index("rr_arb_tree") > names.index("lzc")
    assert names.index("axi_burst_splitter") > names.index("axi_burst_splitter_gran")
    assert all(lib.is_vendored(p) for p in srcs if not p.stem.startswith("tbw_"))
    assert lib.include_dirs(srcs) and lib.verilator_config(srcs)
    own = lib.with_library([lib.SOURCES["asp_fifo"]])
    assert lib.include_dirs(own) == [] and lib.verilator_config(own) == []


@pytest.mark.sim
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
@pytest.mark.parametrize(("cell", "params"), [(c, a) for c, a, _ in POINTS],
                         ids=[c for c, _, _ in POINTS])
def test_cell_first_point(cell, params, tmp_path):
    _ok(run_cell(cell, params, tmp_path))


@pytest.mark.slow_sim
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
@pytest.mark.parametrize(("cell", "params"), [(c, b) for c, _, b in POINTS],
                         ids=[c for c, _, _ in POINTS])
def test_cell_second_point(cell, params, tmp_path):
    _ok(run_cell(cell, params, tmp_path))


def _git(*args, cwd):
    import subprocess

    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_a_bare_commit_pin_is_added_from_a_local_clone_and_verified(tmp_path, monkeypatch):
    """A repository without a release tag (fable5_llm) is pinned by its commit: files are
    taken as committed (not from the clone's working tree), the pin records ``tag: null``,
    and ``verify`` checks them offline and against a fetch by commit hash."""
    up = tmp_path / "up"
    (up / "rtl").mkdir(parents=True)
    _git("init", "-q", cwd=up)
    (up / "rtl" / "a.sv").write_text("module a; endmodule\n")
    (up / "LICENSE").write_text("MIT\n")
    _git("add", ".", cwd=up)
    _git("commit", "-q", "-m", "one", cwd=up)
    commit = _git("rev-parse", "HEAD", cwd=up)
    (up / "rtl" / "a.sv").write_text("module a; wire edited; endmodule\n")  # not committed
    tp = tmp_path / "third_party"
    tp.mkdir()
    (tp / "pin.json").write_text('{"repos": {}}\n')
    monkeypatch.setattr(vendor, "THIRD_PARTY", tp)
    monkeypatch.setattr(vendor, "PIN", tp / "pin.json")
    with pytest.raises(SystemExit, match="cannot fetch commit 1111"):  # not in the clone
        vendor.add_files("up", ["rtl/a.sv"], source=up, new={
            "url": "https://example.invalid/up.git", "commit": "1" * 40, "tag": None,
            "license": "MIT"})
    vendor.add_files("up", ["rtl/a.sv", "LICENSE"], source=up, new={
        "url": "https://example.invalid/up.git", "commit": commit, "tag": None,
        "license": "MIT"})
    repo = vendor.load_pin()["repos"]["up"]
    assert repo["tag"] is None and repo["commit"] == commit and set(repo["files"]) == {
        "rtl/a.sv", "LICENSE"}
    assert (tp / "up" / "rtl" / "a.sv").read_text() == "module a; endmodule\n"
    assert vendor.verify_local() == []
    assert vendor.verify_upstream(sources={"up": up}) == []
    (tp / "up" / "rtl" / "a.sv").write_text("module a; endmodule // patched\n")
    assert vendor.verify_local() == ["up/rtl/a.sv: differs from the pinned upstream file"]


def test_library_file_parameters_resolve_to_this_installation():
    value = lib.param_value("lib:third_party/fable5_llm/rtl/roms/recip_rom.hex")
    assert value.startswith('"/') and value.endswith('recip_rom.hex"')
    assert lib.param_value(8) == 8 and lib.param_value("1'b0") == "1'b0"
    with pytest.raises(FileNotFoundError):
        lib.param_value("lib:third_party/fable5_llm/rtl/roms/missing.hex")
    # the fable5_llm cells are found by name like the PULP ones (rtl/, not src/)
    assert {"fx_recip", "fx_rsqrt", "fx_silu", "fx_pkg"} <= set(lib.vendored())
    srcs = lib.with_library([TB / "rtl" / "tbw_fx_silu.sv"])
    assert [p.stem for p in srcs] == ["fx_pkg", "tbw_fx_silu", "fx_silu"]


def _stated_licence(path) -> str | None:
    """The licence a vendored file's own header states: its SPDX identifier, else
    SHL-0.51 where it cites the Solderpad licence; None when it states none."""
    import re

    head = path.read_text(errors="replace")[:2000]
    m = re.search(r"SPDX-License-Identifier:\s*([\w.+-]+)", head)
    if m:
        return m.group(1)
    return "SHL-0.51" if "SHL-0.51" in head else None


def test_every_vendored_file_is_under_the_licence_the_pin_states():
    """The pin states one licence per repository and, where a file's own header says
    otherwise, that file's licence (``file_licenses``); THIRD_PARTY.md names each such
    file (common_cells' assertions.svh is lowRISC's, Apache-2.0, in an SHL-0.51
    repository)."""
    doc = (vendor.THIRD_PARTY / "THIRD_PARTY.md").read_text()
    wrong = []
    for name, repo in vendor.load_pin()["repos"].items():
        own = repo.get("file_licenses", {})
        assert set(own) <= set(repo["files"]), (name, sorted(set(own) - set(repo["files"])))
        for rel in repo["files"]:
            path = vendor.THIRD_PARTY / name / rel
            if path.suffix not in (".sv", ".svh"):
                continue
            stated = _stated_licence(path)
            if stated is not None and stated != own.get(rel, repo["license"]):
                wrong.append(f"{name}/{rel}: header {stated}, pin "
                             f"{own.get(rel, repo['license'])}")
        for rel, lic in own.items():
            assert f"`{name}/{rel}`" in doc and lic in doc, (name, rel, lic)
    assert not wrong, wrong
