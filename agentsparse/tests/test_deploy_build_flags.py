"""``asp deploy build`` refuses the operator kernel's options in a stream or memory-path
study before anything is packaged or linked.

The operator kernel's options (``--package-only``, ``--strategy``, ``--slr``, ``--ila``,
``--phys-opt``, ``--profile``, ``--engines``, ...) are on every ``asp deploy build``, but
the stream and memory-path builds read none of them: ``--package-only`` went on to start
a link of an hour or more. The seams observed are the two vendor launches every
non-operator build goes through (``memory_path.fpga.build.package_xo`` and
``start_link``), replaced by recorders: no vendor tool runs here.
"""

import pytest

from agentsparse import cli
from agentsparse.harness.memory_path.fpga import build as mp_build

CONFIG = '''PARAMS = {"K": 4}

from agentsparse.flow.params import finalize

finalize(globals())
'''


def _study(tmp_path, harness):
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "su"\n\n'
                                     f'[harness]\nname = "{harness}"\n')
    (root / "model" / "config.py").write_text(CONFIG)
    if harness == "stream":
        from agentsparse.harness.stream import starter
    else:
        from agentsparse.harness.memory_path import starter
    starter.init(root, "su")
    return root


@pytest.fixture
def launches(monkeypatch, isolated_slots):
    seen = []

    def package_xo(prep, *a, **kw):
        seen.append("package_xo")
        return {"ok": True, "xo": "k.xo", "duration_s": 0}

    def start_link(prep, detach=True):
        seen.append("start_link")
        return {"ok": True, "detached": False}

    monkeypatch.setattr(mp_build, "package_xo", package_xo)
    monkeypatch.setattr(mp_build, "start_link", start_link)
    return seen


@pytest.mark.parametrize("harness", ["stream", "memory-path"])
@pytest.mark.parametrize("flag", [["--package-only"], ["--strategy", "Explore"],
                                  ["--slr", "SLR1"], ["--ila"], ["--phys-opt"],
                                  ["--profile"], ["--engines", "su=2"], ["--soft-reset"],
                                  ["--dispatch", "rotation"], ["--engine-pcs", "8"],
                                  ["--bind", "in=HBM[0]"], ["--no-dense-small"],
                                  ["--sequencer"]])
def test_operator_options_refused_before_any_launch(tmp_path, monkeypatch, capsys,
                                                    launches, harness, flag):
    root = _study(tmp_path, harness)
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["-C", str(root), "deploy", "build", "--no-fit-check",
                   "--build-dir", str(tmp_path / "b"), *flag])
    out = capsys.readouterr().out
    assert launches == [], (launches, out)
    assert rc == 2 and flag[0] in out, out


def test_every_operator_only_option_is_tested():
    """The list the refusal uses is the one these tests cover (a new operator option
    added without a test here fails)."""
    from agentsparse.harness import cli as hcli

    assert set(hcli.OPERATOR_ONLY) == {
        "package_only", "strategy", "slr", "ila", "phys_opt", "profile", "engines",
        "soft_reset", "dispatch", "engine_pcs", "bind", "no_dense_small", "sequencer"}


def test_an_operator_study_still_takes_them(tmp_path, monkeypatch, launches):
    from agentsparse.harness.operator import cli as op_cli

    root = tmp_path / "op"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "op"\nflavor = "rtl"\ntop = "u"\n\n'
                                     '[harness]\nname = "operator"\nunit = "u"\n')
    seen = []
    monkeypatch.setattr(op_cli, "deploy_build",
                        lambda args, root, bdir: seen.append(args.package_only) or 0)
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["-C", str(root), "deploy", "build", "--no-fit-check", "--package-only",
                   "--build-dir", str(tmp_path / "b")])
    assert rc == 0 and seen == [True] and launches == []


def test_a_plain_build_still_reaches_the_launch(tmp_path, monkeypatch, capsys, launches):
    """The refusal is about the options, not the build: the stand-ins are reached."""
    root = _study(tmp_path, "memory-path")
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["-C", str(root), "deploy", "build", "--no-fit-check", "--unit", "su",
                   "--build-dir", str(tmp_path / "b")])
    assert launches == ["package_xo", "start_link"], capsys.readouterr().out
    assert rc == 0


@pytest.mark.parametrize("harness", ["stream", "memory-path"])
def test_the_fit_gate_asks_only_for_what_asp_fit_can_run(tmp_path, harness):
    """A large unit of a stream or memory-path study is still refused a link without a fit
    record, but the refusal no longer sends it to `asp fit`, which refuses those studies
    (a dead end): it says no record can be made there and `--no-fit-check` links."""
    import argparse

    from agentsparse import cli as asp_cli
    from agentsparse import results
    from agentsparse.flow import fit, fitcli
    from agentsparse.harness import cli as hcli

    root = _study(tmp_path, harness)
    results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                        metrics={"lut": 106557}, params={"clk_mhz": 300},
                                        unit="su", tools={"vivado": "v"}))
    assert fit.status(root, "su")["large"]
    with pytest.raises(fit.FitError, match=f"the {harness} harness"):  # asp fit refuses
        fitcli._kernel(asp_cli.build_parser().parse_args(["fit"]), root, tmp_path / "fit")
    gate = hcli.fit_gate(root, argparse.Namespace(no_fit_check=False, package_only=False,
                                                  unit=None))
    assert "106,557 LUT" in gate and "--no-fit-check" in gate, gate
    assert f"asp fit cannot build the {harness} harness's kernel" in gate, gate
    assert "Run `asp fit`" not in gate and "run asp fit" not in gate.lower(), gate


def test_the_early_warning_sends_only_an_operator_study_to_asp_fit(tmp_path):
    from agentsparse.flow import fitwarn

    region = {"free_lut": 200000}
    op = fitwarn.warnings(tmp_path, lut=106557, region=region, harness="operator")
    st = fitwarn.warnings(tmp_path, lut=106557, region=region, harness="stream")
    assert "run asp fit" in op[0] and len(st) == 1 and "run asp fit" not in st[0], st
