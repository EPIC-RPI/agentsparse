"""The HLS frame starter's write variant (``asp harness init UNIT --starter frame --flavor
hls --writes``, ``harness/operator/hls``): the read-only unit rendered byte for byte as
before the variant existed, the variant's files, descriptor, tests and points, the B
module (``frame_wr/hw/rtl/fdot_hls_wr_b.sv.tmpl``) proven on its property file with a
mutation caught, and (Vitis present) the generated unit through the whole kernel with
STORE: the log it writes through the slot's write port judged by the harness."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse.harness.operator import hls as op_hls
from agentsparse.harness.operator.model import config
from agentsparse.hwtools.site import tool_path
from agentsparse.verify import prove

TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")

# sha256 of each template rendered for unit "u1" by the framework before the variant existed
READ_ONLY = {
    "hw/fv/fdot_hls_props.sv.tmpl":
        "9e7cd8769977ce84fbab954d8f0c55581d7071e1eed50a5b9426d5502f5fff72",
    "hw/hls/directives.tcl.tmpl":
        "3eb4902236473cfc6331e2dc37378b149d8f47b7dd08595642b33e81c6c91721",
    "hw/hls/fdot_hls.cpp.tmpl": "27d877438c396eb25e43c8aa52379b1677e00e74b06e3fdc8cff7cfc0caf74a2",
    "hw/hls/fdot_hls.h.tmpl": "a2fa1a19125233730bec06d3533cba88b92a41bebe806f94e41c90de1e36f4b9",
    "hw/hls/fdot_hls_stages.h.tmpl":
        "8f0eb5f4c8b47729abac63574e0e3d06fb80701f7b42c79031b7964f356bfa03",
    "hw/rtl/fdot_hls.sv.tmpl": "f3d2a5189c2006ecd1b3d995df59d90619b9f4e26ba331a443f868ef75a76419",
    "model/gen_vectors.py.tmpl": "4f68a7c3c36798176c75d60dae0e9046067d1e170d0bde87aef9b45db5148de7",
    "tb/hls/tb_fdot_hls.cpp.tmpl":
        "32d961060924001d49e9d5d132e0c68ca6b1bf132d9399ac71c01ff66fe3c7cd",
    "walkthrough.md.tmpl": "7254a01b0d36e6df06857279402331340b5e3e5f97a29eb26a270baa53d14871",
}



def _template() -> Path:
    """The template checkout beside the package, else the site's; a skip without either
    (a worktree under the ci tier's empty site file), as tests/test_starter_golden_env.py."""
    from agentsparse.flow import new

    tpl = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"
    if (tpl / "template.toml").is_file():
        return tpl
    try:
        return new.template_dir(None)
    except new.NewError as exc:
        pytest.skip(f"no study template: {exc}")


def _render(rel: str, writes: bool, unit: str = "u1", root: Path = op_hls.TEMPLATES) -> str:
    return op_hls.renamed(op_hls.variant((root / rel).read_text(), writes), unit)


def test_read_only_unit_is_rendered_as_before():
    for rel, sha in READ_ONLY.items():
        assert hashlib.sha256(_render(rel, False).encode()).hexdigest() == sha, rel
    for rel in READ_ONLY:
        for writes in (False, True):
            assert "@wr" not in _render(rel, writes) and "@ro" not in _render(rel, writes)
    wr = _render("hw/rtl/fdot_hls.sv.tmpl", True)
    assert ".m_axi_res_WSTRB   (wr_dstrb)" in wr and "u1_wr_b u_wr_b" in wr
    assert "max_write_burst_length=16" in _render("hw/hls/fdot_hls.cpp.tmpl", True)


def test_a_unit_named_like_the_token_is_renamed_once():
    text = _render("hw/rtl/fdot_hls.sv.tmpl", False, unit="fdot_hls")
    assert "fdot_hls_hls" not in text and "fdot_hls_gen_fdot_hls u_core" in text
    assert "module fdot_hls (" in text


def _study(tmp: Path, writes: bool) -> Path:
    from agentsparse.flow import new
    from agentsparse.harness.operator import cli as op_cli

    tpl = _template()
    root = tmp / "fdw"
    new.create(root, flavor="hls", template=tpl, harness="operator", git=False)
    assert op_cli.init(root, "fdot_hls", "frame", flavor="hls", writes=writes) == 0
    return root


def test_write_variant_files_and_model_tests(tmp_path):
    root = _study(tmp_path, True)
    for rel in ("hw/rtl/fdot_hls_wr_b.sv", "hw/fv/fdot_hls_wr_b_props.sv",
                "hw/rtl/gen/op_wr_params.svh"):
        assert (root / rel).is_file(), rel
    assert '"STORE": 0' in (root / "model/config.py").read_text()
    assert '("DENSE", "STORE")' in (root / "model/config.py").read_text()
    pts = json.loads((root / "harness_points.json").read_text())
    assert pts[-1]["params"] == {"DENSE": 0, "STORE": 1}
    assert "store_writes_the_log" in (root / "tb/fdot_hls/test_fdot_hls.py").read_text()
    assert "#define SLOT_WR_PEND_W 6" in (root / "hw/hls/gen/slot.h").read_text()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "model"], cwd=root, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    from agentsparse.harness.operator import units

    u = units.from_study(root, "fdot_hls")
    assert [o["name"] for o in u.operands] == ["x", "k", "log"]
    assert u.golden_resident is not None and "STORE" in u.per_call
    # the read-only conversion keeps none of it
    ro = _study(tmp_path / "ro", False)
    assert not (ro / "hw/rtl/fdot_hls_wr_b.sv").exists()
    assert "STORE" not in (ro / "model/config.py").read_text()


def test_writes_needs_the_hls_frame_starter(tmp_path, capsys):
    from agentsparse.flow import new
    from agentsparse.harness.operator import cli as op_cli

    root = tmp_path / "r"
    new.create(root, flavor="rtl", template=_template(), harness="operator", git=False)
    assert op_cli.init(root, "fdot", "frame", flavor="rtl", writes=True) == 2
    assert "--writes is the HLS frame unit's write variant" in capsys.readouterr().out


B_SRC = "hw/rtl/fdot_hls_wr_b.sv.tmpl"
B_PROPS = "hw/fv/fdot_hls_wr_b_props.sv.tmpl"


def _prove_b(tmp: Path, rtl_text: str) -> prove.Proof:
    gen = tmp / "gen"
    config.emit(gen)
    rtl = tmp / "u1_wr_b.sv"
    rtl.write_text(rtl_text)
    props = tmp / "u1_wr_b_props.sv"
    props.write_text(_render(B_PROPS, True, root=op_hls.WR_TEMPLATES))
    pf = prove.parse(props)  # the file's budget: k-induction
    return prove.prove_one("u1_wr_b", pf, [rtl], [gen], {}, tmp / "run",
                           budget=prove.Budget(timeout=600).over(pf.budget))


@needs_sby
def test_b_module_proves_and_a_mutation_is_caught(tmp_path):
    text = _render(B_SRC, True, root=op_hls.WR_TEMPLATES)
    r = _prove_b(tmp_path / "ok", text)
    assert r.status == "proven", r
    old = "assign b_valid = (issued_q - wr_pending) != given_q;"
    assert old in text
    bad = text.replace(old, "assign b_valid = issued_q != given_q;")  # B before the ack
    r = _prove_b(tmp_path / "bad", bad)
    assert r.status == "counterexample", r


@pytest.mark.skipif(not (tool_path("vitis_hls") and tool_path("verilator")),
                    reason="vitis_hls or verilator absent")
def test_write_variant_generated_and_judged_in_the_kernel(tmp_path):
    """Vitis generates the writing unit; the regress runs its C testbench (STORE case),
    the unit bench (WritePort) and the harness step, where the STORE point's log is read
    back and judged against golden_resident."""
    from agentsparse.flow import regress
    from agentsparse.harness.operator import cli as op_cli

    root = _study(tmp_path, True)
    out = regress.Run(root, through="sim_rtl", regen=True, record=False, echo=lambda s: None).run()
    assert out["ok"], out["steps"]
    pts = [p for p in json.loads((root / "harness_points.json").read_text())
           if (p.get("params") or {}).get("STORE")]
    runs = op_cli.run_points(pts, "fastsim", root, {"build_dir": tmp_path / "k"})
    assert runs and all(r["bit_exact"] for r in runs), runs
    assert all(r["resident"]["log"]["bit_exact"] for r in runs)


def test_regen_refreshes_the_slot_headers(tmp_path):
    """Found by a KV-writer study: a study converted before the slot had WR_PEND_W kept a slot.h
    without it and no op_wr_params.svh, and `asp regress --regen` (which rewrote
    params.h) and the mirror step said nothing. Now the mirror step fails on a stale or
    missing slot header and --regen rewrites it."""
    from agentsparse.flow import regress

    root = _study(tmp_path, True)
    assert regress.Run(root, through="mirror", regen=True, record=False,
                       echo=lambda s: None).run()["ok"]  # params.h as the starter leaves it
    slot = root / "hw/hls/gen/slot.h"
    wr = root / "hw/rtl/gen/op_wr_params.svh"
    slot.write_text("\n".join(ln for ln in slot.read_text().splitlines()
                              if "WR_" not in ln) + "\n")
    wr.unlink()
    assert op_hls.stale_headers(root) == ["hw/hls/gen/slot.h", "hw/rtl/gen/op_wr_params.svh"]
    r = regress.Run(root, through="mirror", record=False, echo=lambda s: None)
    res = r.run()
    assert not res["ok"] and "slot.h" in json.dumps(res["steps"]), res["steps"]
    r = regress.Run(root, through="mirror", regen=True, record=False, echo=lambda s: None)
    assert r.run()["ok"]
    assert "#define SLOT_WR_PEND_W 6" in slot.read_text()
    assert wr.read_text() == config.wr_header_text(config.params())
    assert op_hls.stale_headers(root) == []
    # a read-only unit's study gets no write header
    ro = _study(tmp_path / "ro", False)
    assert op_hls.stale_headers(ro) == [] and not (ro / "hw/rtl/gen/op_wr_params.svh").exists()
