"""A harness study's harness header follows the study's parameters, or the flow refuses.

A stream study's RTL takes its port widths from ``hw/rtl/gen/st_params.svh`` while its
testbench takes them from the study's parameters (``ASP_PARAMS``), so a ``--set IN_W=64``
point (``asp sim``, ``asp regress``, ``asp synth``, ``asp sweep``) that rendered only
``params.svh`` simulated a 32-bit port against 64-bit words, and ``--regen`` left the
committed harness header at the old width under a passing mirror step.
The memory-path harness's header cannot follow a study parameter (its testbenches drive
the harness defaults), so a study parameter of one of its names at another value is
refused. Expected values come from the ``--set`` values themselves, not from the render.
"""

import re
from pathlib import Path

import pytest

from agentsparse.flow import params, regress
from agentsparse.harness.lib import cocotb_run

CONFIG = '''PARAMS = {{
    "IN_W": {in_w},
    "OUT_W": 64,
    "CFG_W": 32,
    "K": 4,
}}

from agentsparse.flow.params import finalize

finalize(globals())
'''


def _defines(path: Path, prefix: str) -> dict[str, str]:
    return dict(re.findall(rf"(?m)^`define[ \t]+{prefix}(\w+)[ \t]+(\S+)", path.read_text()))


def _study(tmp_path: Path, harness: str, config: str) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "su"\n\n'
                                     f'[harness]\nname = "{harness}"\n')
    (root / "model" / "config.py").write_text(config)
    if harness == "stream":
        from agentsparse.harness.stream import starter
    else:
        from agentsparse.harness.memory_path import starter
    starter.init(root, "su")
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    return root


def test_stream_header_follows_an_overridden_point(tmp_path):
    root = _study(tmp_path, "stream", CONFIG.format(in_w=32))
    gen = tmp_path / "point" / "gen"
    params.mirror_check(root, "rtl", {"IN_W": 64}, gen)
    got = _defines(gen / "st_params.svh", "ST_")
    assert got["IN_W"] == "64" and got["IN_BYTES"] == str(64 // 8), got
    assert _defines(gen / "params.svh", "")["IN_W"] == "64"
    # the committed header stays at the base point
    assert _defines(root / "hw/rtl/gen/st_params.svh", "ST_")["IN_W"] == "32"


def test_stream_regen_rewrites_and_the_mirror_catches_a_stale_harness_header(tmp_path):
    root = _study(tmp_path, "stream", CONFIG.format(in_w=32))
    committed = root / "hw" / "rtl" / "gen" / "st_params.svh"
    old = committed.read_text()
    (root / "model" / "config.py").write_text(CONFIG.format(in_w=64))
    params.mirror_check(root, "rtl", {}, committed.parent, regen=True)
    assert _defines(committed, "ST_")["IN_W"] == "64"
    committed.write_text(old)  # params.svh current, the harness header at the old width
    with pytest.raises(params.ParamError, match="st_params.svh"):
        params.mirror_check(root, "rtl", {}, committed.parent)
    with pytest.raises(params.ParamError, match="IN_W=12"):  # the harness's own range check
        params.mirror_check(root, "rtl", {"IN_W": 12}, tmp_path / "g", regen=True)


def test_regress_point_puts_the_harness_header_first_on_the_include_path(tmp_path):
    """asp regress / synth / sweep run a point through flow.regress.Run: the point's
    harness header must be in the directory searched first (synthesis reads it there)."""
    root = _study(tmp_path, "stream", CONFIG.format(in_w=32))
    run = regress.Run(root, overrides={"IN_W": 128, "OUT_W": 128}, through="mirror",
                      record=False, echo=None)
    out = run.run()
    assert out["ok"], out
    first = run.design_incdirs([])[0] / "st_params.svh"
    got = _defines(first, "ST_")
    assert (got["IN_W"], got["OUT_W"]) == ("128", "128"), got
    assert "st_params.svh" in out["steps"][0]["detail"]


def test_memory_path_study_parameters_of_harness_names_are_the_study_s_own(tmp_path):
    """A memory-path study's ADDR_W or BEAT_W is its own macro (`ADDR_W in params.svh); the
    harness's is `MP_ADDR_W, and neither its header nor the study's testbenches take the
    study's value (asp sim / regress / synth), so no point is refused for it and
    mp_params.svh is never rendered from it (the first fix refused
    these)."""
    cfg = CONFIG.format(in_w=32).replace('"K": 4,', '"K": 4,\n    "ADDR_W": 10,')
    root = _study(tmp_path, "memory-path", cfg)
    committed = root / "hw" / "rtl" / "gen" / "mp_params.svh"
    gen = tmp_path / "g"
    params.mirror_check(root, "rtl", {"ADDR_W": 12}, gen)
    assert _defines(gen / "params.svh", "")["ADDR_W"] == "12"
    assert not (gen / "mp_params.svh").exists()
    assert _defines(committed, "MP_")["ADDR_W"] == "64"  # the harness's, untouched


def test_asic_design_point_carries_the_harness_header(tmp_path):
    """asp asic --set renders the point's headers itself (asic.design.from_study): the
    point's st_params.svh must be first on its include path, whether or not a sim or a
    regression ran at that point before."""
    from agentsparse.asic import design

    root = _study(tmp_path, "stream", CONFIG.format(in_w=32))
    d = design.from_study(root, {"IN_W": 128, "OUT_W": 128})
    first = Path(d.include_dirs[0])
    assert _defines(first / "params.svh", "")["IN_W"] == "128"
    got = _defines(first / "st_params.svh", "ST_")
    assert (got["IN_W"], got["OUT_W"]) == ("128", "128"), got


AVAILABLE, WHY = cocotb_run.available()


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_asp_sim_at_a_wider_point_of_a_stream_study(tmp_path):
    """The reported crash: ``asp sim <unit> --set IN_W=64`` drove 64-bit words into the
    32-bit port of the committed header."""
    from agentsparse.flow import sim

    root = _study(tmp_path, "stream", CONFIG.format(in_w=32))
    r = sim.run("su", root=root, overrides={"IN_W": 64}, echo=None)
    assert r["ok"] and r.get("passed") == 1, r.get("failures") or r.get("error") or r


# ── the starter's golden test reads the study's widths outside the flow ──────────────────


def test_the_stream_starters_model_test_reads_the_studys_widths(tmp_path, monkeypatch):
    """Found in use (2026-11-27): outside the flow (``python -m pytest model``) the starter's
    model test and bench took the harness defaults (IN_W 32) in a study whose config set
    256, and every wider word was refused. They read the study's model/config.py now."""
    import subprocess
    import sys

    from agentsparse.harness.stream.model import config as st_config

    root = _study(tmp_path, "stream", CONFIG.format(in_w=256))
    import os

    import agentsparse

    env = {k: v for k, v in os.environ.items()
           if k not in ("ASP_PARAMS", "ASP_TB_PARAMS", "ASP_TB_ST_PARAMS")}
    env["PYTHONPATH"] = os.pathsep.join([str(Path(agentsparse.__file__).parents[1]),
                                         env.get("PYTHONPATH", "")])
    probe = ("import sys; sys.path.insert(0, 'model'); import test_su; "
             "print(test_su.P['IN_W'], test_su.P['OUT_W'])")
    out = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                         capture_output=True, text=True)
    assert out.stdout.split() == ["256", "64"], out.stdout + out.stderr
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "model/test_su.py"], cwd=root, env=env, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stdout[-2000:]
    # the bench's P (tb/common: env_params() with no argument): the study above the cwd
    for k in ("ASP_PARAMS", "ASP_TB_PARAMS", "ASP_TB_ST_PARAMS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(root / "tb" / "su")
    assert st_config.env_params()["IN_W"] == 256
    monkeypatch.chdir(tmp_path)  # outside any study: the harness defaults, as before
    assert st_config.env_params()["IN_W"] == st_config.PARAMS["IN_W"]
    # inside the flow its effective values win, an explicit mapping only outside it
    monkeypatch.setenv("ASP_PARAMS", '{"IN_W": 64}')
    assert st_config.env_params({"IN_W": 256})["IN_W"] == 64
