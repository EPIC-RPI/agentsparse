"""A kernel holding units of two studies (``runtime.open_kernel``, ``runtime/multi.py``;
``[harness.kernel]``, ``harness/operator/composite.py``; scenario records,
``bridge/scenario.py``).

Two throwaway studies, each with what every study has and what collides when two are in
one process or one kernel: a ``model/config.py`` (module ``config``) and a generated
``hw/rtl/gen/params.svh`` (guard ``PARAMS_SVH``). Study W's unit is the write-port test
unit ``op_kv_strb`` (``tests/data/op_kv_strb``; its image ``img [n, 32]``), study R's a
plain reader ``rdr`` (``op_rd_probe``'s RTL under another name, its image ``img [n]``,
reading a macro from R's ``params.svh``). One card tensor is W's write target and R's read
source (``CardTensor.view``)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import fastsim, headers, units
from agentsparse.harness.operator.model import config
from agentsparse.harness.operator.model import rd_probe as rp
from agentsparse.runtime.session import RuntimeCallError

DATA = Path(__file__).parent / "data" / "op_kv_strb"
RTL = Path(__file__).parents[1] / "agentsparse" / "harness" / "operator" / "rtl"
FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"cocotb absent: {WHY_C}")

sys.path.insert(0, str(DATA))
import kv_strb_model as ksm  # noqa: E402

BB = ksm.BB
N_BEATS = 64

W_DESC = '''"""op_kv_strb in study W: its image as [beats, 32]."""
from config import PARAMS
from kv_strb_model import BB, golden, golden_resident  # noqa: F401

assert PARAMS["W_ONLY"] == 1, PARAMS  # study W's own config.py, not R's
SIGNATURE = {"unit": "op_kv_strb", "golden": "kv_strb_model:golden",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                           "shape": ["frames", 2 * BB], "layout": "row"},
                          {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                           "shape": ["beats", BB], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                     "layout": "row"}}


def cfg_user(params):
    return 0
'''

R_DESC = '''"""rdr in study R: op_rd_probe's reader under another name, its image as [bytes]."""
from config import PARAMS

from agentsparse.harness.operator.model.rd_probe import rd_probe  # noqa: F401

assert PARAMS["R_ONLY"] == 2, PARAMS  # study R's own config.py, not W's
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


def _study(root: Path, name: str, top: str, desc: str, cfg: str, params_svh: str) -> Path:
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "results").mkdir()
    config.emit(root / "hw" / "rtl" / "gen")
    (root / "hw" / "rtl" / "gen" / "params.svh").write_text(
        "`ifndef PARAMS_SVH\n`define PARAMS_SVH\n" + params_svh + "`endif\n")
    (root / "model" / f"{top}.py").write_text(desc)
    (root / "model" / "config.py").write_text(f'"""{name}"""\nPARAMS = {cfg}\n')
    (root / "study.toml").write_text(
        f'[study]\nname = "{name}"\nvisibility = "open"\nflavor = "rtl"\ntop = "{top}"\n\n'
        f'[harness]\nname = "operator"\nbaseline = "none"\nunit = "{top}"\n')
    return root


def _studies(tmp: Path, reader_reads: str = "RDR_W") -> tuple[Path, Path]:
    w = _study(tmp / "w", "w", "op_kv_strb", W_DESC, '{"W_ONLY": 1}', "`define WA 1\n")
    shutil.copy(DATA / "op_kv_strb.sv", w / "hw" / "rtl" / "op_kv_strb.sv")
    shutil.copy(DATA / "kv_strb_model.py", w / "model" / "kv_strb_model.py")
    r = _study(tmp / "r", "r", "rdr", R_DESC, '{"R_ONLY": 2}', "`define RDR_W 7\n")
    src = (RTL / "op_rd_probe.sv").read_text().replace("op_rd_probe", "rdr")
    src = src.replace('`include "op_params.svh"\n',
                      '`include "op_params.svh"\n`include "params.svh"\n', 1)
    src = src.replace("module rdr (", "/* verilator lint_off UNUSEDPARAM */\n"
                      f"localparam int RdrCheck = `{reader_reads};\n"
                      "/* verilator lint_on UNUSEDPARAM */\nmodule rdr (", 1)
    (r / "hw" / "rtl" / "rdr.sv").write_text(src)
    return w, r


def make_pair(tmp: Path) -> tuple[Path, Path]:
    """The two studies as git checkouts, W declaring the kernel with R's unit pinned
    (``[harness.kernel]``): ``asp -C <tmp>/w deploy build`` builds it (the card test's
    bitstream, ``tests/test_card_kernel_studies.py``)."""
    w, r = _studies(tmp)
    head = _commit(r)
    with open(w / "study.toml", "a") as f:
        f.write(f'\n[harness.kernel]\nunits = ["op_kv_strb", "../r::rdr"]\n'
                f'pins = {{ "../r" = "{head[:12]}" }}\n')
    _commit(w)
    return w, r


def _calls(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, N_BEATS * BB, dtype=np.uint8)
    w = np.stack([ksm.frame(0, 40 + k, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes(),
                            strb=(0x00FF00FF << k) if k == 1 else None) for k in range(3)])
    probe = rp.sequential(N_BEATS * BB, beats=16)[None, :]
    after = ksm.run(w, img)[1]
    return {"img": img, "w": w, "probe": probe, "after": after,
            "want": rp.rd_probe(probe, after), "stale": rp.rd_probe(probe, img)}


def _writer_then_reader(backend: str, tmp: Path, **opts) -> dict:
    w, r = _studies(tmp)
    c = _calls()
    with runtime.open_kernel(backend, [f"{w}::op_kv_strb", f"{r}::rdr"], **opts) as k:
        assert k.units == ["op_passthrough", "op_kv_strb", "rdr"]
        t = k.to(c["img"], name="kv")  # the reader's img [n] ...
        beats = t.view((N_BEATS, BB))  # ... and the writer's img [beats, 32]
        k.call("op_kv_strb", c["w"], beats)
        z = k.call("rdr", c["probe"], t)
        held = t.cpu()
        cnt = k["rdr"].counters()
    return {"z": z, "held": held, "counters": cnt, **c}


def _check(got: dict) -> None:
    assert not np.array_equal(got["want"], got["stale"])  # the test can tell
    assert np.array_equal(got["held"], got["after"])
    assert np.array_equal(got["z"], got["want"])


def test_two_studies_keep_their_own_model_modules(tmp_path):
    """Both descriptors import ``config``: each gets its own study's (before, the second
    study's descriptor saw the first's ``config`` and failed)."""
    w, r = _studies(tmp_path)
    a = units.get(f"{w}::op_kv_strb")
    b = units.get(f"{r}::rdr")
    assert a.param_defaults == {"W_ONLY": 1} and b.param_defaults == {"R_ONLY": 2}
    assert units.get(f"{w}::op_kv_strb").param_defaults == {"W_ONLY": 1}  # again, either order


def test_a_view_shares_the_memory_and_refuses_padding(tmp_path):
    with runtime.open("golden", "op_passthrough") as s:
        t = s.to(np.arange(256, dtype=np.uint8))
        v = t.view((8, 32))
        assert np.array_equal(v.cpu().reshape(-1), np.arange(256, dtype=np.uint8))
        v.write(np.full((1, 32), 7, dtype=np.uint8), at=2)
        assert (t.cpu()[64:96] == 7).all()
        with pytest.raises(RuntimeCallError, match="no beat padding"):
            t.view((16, 16))  # rows of 16 bytes are padded to a beat each
        v.free()
        assert not t.freed and np.array_equal(t.cpu()[:4], [0, 1, 2, 3])
        v2 = t.view(256)
        t.free()
        assert v2.freed


def test_kernel_of_two_studies_on_golden(tmp_path):
    _check(_writer_then_reader("golden", tmp_path))


@needs_fast
@pytest.mark.sim
def test_kernel_of_two_studies_on_fastsim(tmp_path):
    """One compiled kernel with both units (R's params.svh found by R's RTL although W's
    has the same name and guard), the writer's image read by the reader."""
    got = _writer_then_reader("fastsim", tmp_path, build_dir=tmp_path / "b")
    _check(got)
    assert len(list((tmp_path / "b").glob("fastsim_op_krnl_*"))) == 1
    assert (tmp_path / "b" / "kernel_inc" / "units" / "params.svh").read_text().count("RDR_W")


@needs_cocotb
@pytest.mark.sim
def test_kernel_of_two_studies_on_cocotb(tmp_path):
    _check(_writer_then_reader("sim", tmp_path, build_dir=tmp_path / "b"))


def test_one_include_path_refuses_two_meanings(tmp_path):
    """W's RTL also reads params.svh (a macro only W's defines): one include path cannot
    serve both, and the merge says so naming both files."""
    w, r = _studies(tmp_path)
    src = w / "hw" / "rtl" / "op_kv_strb.sv"
    src.write_text(src.read_text().replace('module op_kv_strb', '`include "params.svh"\n'
                                           'localparam int WaCheck = `WA;\nmodule op_kv_strb', 1))
    groups = [("op_kv_strb (w)", [w / "hw" / "rtl" / "gen"], [src]),
              ("rdr (r)", [r / "hw" / "rtl" / "gen"], [r / "hw" / "rtl" / "rdr.sv"])]
    with pytest.raises(headers.HeaderConflict, match="both include \"params.svh\""):
        headers.merge(tmp_path / "inc", groups)
    one = headers.merge(tmp_path / "inc1", groups[1:])
    assert [p.name for p in sorted(one[0].iterdir())] == ["mp_params.svh", "op_params.svh",
                                                          "params.svh"]


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


def _commit(root: Path) -> str:
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


def test_harness_kernel_declaration_pins_and_build_json(tmp_path):
    """[harness.kernel] in W names R's unit relative to W and pins R: the pin is checked,
    the kernel prepared from W records both studies' commits and the declaration."""
    import argparse

    from agentsparse import study
    from agentsparse.harness import cli as hcli
    from agentsparse.harness.operator import cli as op_cli
    from agentsparse.harness.operator import composite

    w, r = _studies(tmp_path)
    head = _commit(r)
    with open(w / "study.toml", "a") as f:
        f.write(f'\n[harness.kernel]\nunits = ["op_kv_strb", "../r::rdr"]\n'
                f'pins = {{ "../r" = "{head[:9]}" }}\n')
    _commit(w)
    st = study.load(w)
    assert composite.refs(st, w) == ["op_kv_strb", f"{r.resolve()}::rdr"]
    assert composite.check(st, w) == []
    ns = argparse.Namespace(unit=None, src=None, soft_reset=True, sequencer=False,
                            no_dense_small=True, engines=None, engine_pcs=None, dispatch=None,
                            bind=None, strategy=None, slr=None, profile=False, ila=False,
                            phys_opt=False, no_fit_check=False, package_only=False)
    assert hcli.kernel_units(st, ns) == composite.refs(st, w)
    assert hcli.fit_gate(w, ns) == ""  # no synthesis records: nothing large known
    prep = op_cli.prepare_kernel(ns, w, tmp_path / "k")
    b = json.loads((tmp_path / "k" / "build.json").read_text())
    assert b["units"] == ["op_passthrough", "op_kv_strb", "rdr"] == prep["units"]
    assert b["kernel"]["pins"] == {str(r.resolve()): head[:9]}
    assert b["studies"][str(r.resolve())]["commit"] == head
    assert set(b["study_units"]) == {"op_kv_strb", "rdr"}
    assert "RDR_W" in (tmp_path / "k" / "gen_units" / "params.svh").read_text()
    # R moves off its pin, or has no pin: refused
    (r / "model" / "note.py").write_text("x = 1\n")
    _git(r, "add", "-A")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "moved")
    assert "the pin" in " ".join(composite.check(st, w))
    with pytest.raises(SystemExit, match="harness.kernel"):
        op_cli.prepare_kernel(ns, w, tmp_path / "k2")
    st.harness["kernel"]["pins"] = {}
    assert "has no pin" in " ".join(composite.check(st, w))


def _synth_record(root: Path, unit: str, lut: int) -> None:
    from agentsparse.results import records as rec_mod

    rec = rec_mod.record(root, link="cost", tier="synth_fpga", metrics={"lut": (lut, "count")},
                         unit=unit, estimated=False, tools={"vivado": "test"})
    rec_mod.append(root, rec)


def test_fit_gate_looks_in_each_study_and_at_the_pair(tmp_path):
    from agentsparse.harness.operator import composite

    w, r = _studies(tmp_path)
    for root in (w, r):
        _commit(root)
    names = ["op_kv_strb", f"{r.resolve()}::rdr"]
    _synth_record(w, "op_kv_strb", 18_000)
    _synth_record(r, "rdr", 20_000)
    why = composite.fit_gate(w, names)
    assert "38,000 LUT together" in why and "no asp fit record of a kernel holding all" in why
    _synth_record(r, "rdr", 40_000)  # now large alone, and no fit of a kernel holding it
    assert "rdr (r) synthesized at 40,000 LUT" in composite.fit_gate(w, names)
    assert composite.fit_gate(w, ["op_kv_strb"]) == ""  # one study: the old gate's


def test_scenario_digest_is_the_same_host_driven_and_recorded(tmp_path):
    """The same calls made by the host and recorded into a program name one scenario; the
    record of the host-driven run judges every call; the dossier helpers keep it out of
    every other table."""
    from agentsparse.bridge import scenario
    from agentsparse.dossier.evidence import is_call_path_run, is_program_run
    from agentsparse.runtime.session import call_identity

    w, r = _studies(tmp_path)
    c = _calls()
    refs = [f"{w}::op_kv_strb", f"{r}::rdr"]
    with runtime.open_kernel("golden", refs) as k:
        log = scenario.Log(k, "w_then_r")
        t = k.to(c["img"])
        log.initial("kv", t)
        log.call("op_kv_strb", c["w"], t.view((N_BEATS, BB)), want=ksm.run(c["w"], c["img"])[0],
                 images={"kv": (t, c["after"])})
        log.call("rdr", c["probe"], t, want=c["want"])
        log.end("kv", t, c["after"])
        doc = log.document()
    with runtime.open_kernel("golden", refs) as k:
        t = k.to(c["img"])
        with k.program() as prog:
            k.call("op_kv_strb", c["w"], t.view((N_BEATS, BB)))
            k.call("rdr", c["probe"], t)
        ids = [call_identity(rc.plan) for rc in prog.calls]
    assert doc["scenario_sha256"] == scenario.scenario_digest(doc["initial"], ids)
    rec = scenario.build(None, doc)
    m = {k: v["value"] for k, v in rec["metrics"].items()}
    assert rec["ok"] and m["calls_equal"] == 2 and m["images_equal"] == 1 and m["end_bit_exact"]
    assert rec["tools"]["scenario_run"] == "1" and rec["tools"]["mode"] == "host"
    assert rec["unit"] == "op_kv_strb+rdr"
    assert is_call_path_run(rec) and not is_program_run(rec)
    # a negative control: the reference of a skipped write, the check must fail
    bad = json.loads(json.dumps(doc))
    bad["calls"][1]["bit_exact"] = False
    ctl = scenario.build(None, bad, control="write skipped")
    assert ctl["ok"] and ctl["metrics"]["control_caught"]["value"] is True
    assert not scenario.build(None, bad)["ok"]


@needs_fast
@pytest.mark.sim
def test_scenario_as_one_program_on_fastsim(tmp_path):
    """The writer then the reader as one sequencer program (the kernel with soft reset):
    the reader's output and the image at the end equal the references, with the host
    run's scenario digest."""
    from agentsparse.bridge import scenario

    w, r = _studies(tmp_path)
    c = _calls()
    with runtime.open_kernel("golden", [f"{w}::op_kv_strb", f"{r}::rdr"]) as k:
        t = k.to(c["img"])
        with k.program() as prog:
            k.call("op_kv_strb", c["w"], t.view((N_BEATS, BB)))
            k.call("rdr", c["probe"], t)
        prog.compile(units=k.units)
        run = prog.run_fastsim(mode="seq", build_dir=tmp_path / "b", soft_reset=True,
                               extra_regions=[(t.address, t.nbytes)])
        assert run.get("ok"), run.get("log_tail")
        doc = scenario.from_program(prog, run, name="w_then_r", backend="fastsim",
                                    kernel_units=k.units,
                                    initial={"kv": scenario._sha(c["img"].tobytes())},
                                    wants=[ksm.run(c["w"], c["img"])[0], c["want"]],
                                    images={"kv": (0, c["after"])})
    rec = scenario.build(None, doc)
    assert rec["ok"], rec["note"]
    assert rec["tools"]["mode"] == "seq" and rec["tools"]["program_sha256"]
    assert rec["metrics"]["end_bit_exact"]["value"] is True
