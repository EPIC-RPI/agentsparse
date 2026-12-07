"""`asp harness describe`: what a newcomer needs before writing the contract's Interface
section, printed by the tool. A cold-start user could not learn the stream harness's ports
or how its widths are set without reading a README inside the package tree, and
`asp harness --help` said init gives "a unit (memory-path) or a cell (replay)"."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.harness import DEFAULT_BASELINES, harness_names


def _out(capsys, *argv) -> str:
    capsys.readouterr()
    assert cli.main(list(argv)) == 0
    return capsys.readouterr().out


def test_stream_description_has_ports_parameters_width_rule_and_baseline(capsys):
    out = _out(capsys, "harness", "describe", "stream")
    for port in ("cfg_user", "in_valid", "in_ready", "in_data", "in_last", "out_valid",
                 "out_ready", "out_data", "out_last"):
        assert re.search(rf"\b{port}\b", out), port
    assert "ST_IN_W" in out and "IN_W" in out and "OUT_W" in out and "CFG_W" in out
    assert re.search(r"IN_W\s+32", out) and re.search(r"OUT_W\s+64", out)  # the defaults
    assert "one dividing the other" in out
    assert "model/config.py" in out and "--regen" in out  # how to set them
    assert "st_passthrough" in out and "like for like" in out
    assert "sink" in out and "throttled" in out  # the consumer modes


@pytest.mark.parametrize("name", sorted(DEFAULT_BASELINES))
def test_every_harness_is_described(capsys, name):
    out = _out(capsys, "harness", "describe", name)
    assert DEFAULT_BASELINES[name] in out


def test_init_help_names_every_harness(capsys):
    with pytest.raises(SystemExit):
        cli.main(["harness", "--help"])
    out = capsys.readouterr().out
    init = re.search(r"\n\s+init\s+(.*?)\n\s{4}\S", out, re.S).group(1)
    for name in harness_names():
        assert name in init, (name, init)
    assert re.search(r"\n\s+describe\s", out)


def test_the_contract_step_points_at_the_harness_description():
    import agentsparse.guide as g

    data = Path(g.__file__).parent / "skilldata"
    for skill in ("study-contract", "harness-fit"):
        assert "asp harness describe" in (data / skill / "SKILL.md").read_text(), skill


def test_asp_next_contract_step_names_the_description_first(tmp_path):
    from test_guide import make_study

    from agentsparse import guide

    root = make_study(tmp_path, status=None, git=False)  # brief written, no contract yet
    toml = root / "study.toml"
    text = toml.read_text()
    toml.write_text(re.sub(r'(?m)^name\s*=\s*"none"', 'name = "stream"', text)
                    if re.search(r'(?m)^name\s*=\s*"none"', text)
                    else text + '\n[harness]\nname = "stream"\nbaseline = "st_passthrough"\n')
    step = guide.steps(guide.read(root, lint=False))[0]
    assert step.phase == "contract", step
    assert step.commands and step.commands[0].startswith("asp harness describe stream")


def _rtl_ports(path: Path, module: str) -> list[str]:
    """This test's own reading of a module's ANSI port names."""
    text = path.read_text()
    body = re.search(rf"\bmodule\s+{module}\b.*?\((.*?)\);", text, re.S).group(1)
    return re.findall(r"(?m)^\s*(?:input|output)\b[^/\n]*?\b([A-Za-z_]\w*)\s*,?\s*(?://.*)?$",
                      body)


def _section(out: str, head: str) -> str:
    return out.split(head, 1)[1].split("\n\n", 1)[0]


def test_mem_ctrl_gives_the_ports_of_each_slot(capsys):
    """A mem-ctrl unit replaces the read-data slot or the request slot, and the
    request slot's module has other ports; "a unit in this harness has the same" was untrue
    for half its units."""
    from agentsparse.harness.mem_ctrl.model import config

    out = _out(capsys, "harness", "describe", "mem-ctrl")
    assert "a unit in this harness has the same" not in out
    p = config.params()
    rtl = Path(config.__file__).resolve().parents[1] / "rtl"
    for key in ("RD_SLOT", "REQ_SLOT"):
        module = p[key]
        sec = _section(out, f"`{module}`")
        listed = re.findall(r"(?m)^\s+(?:input|output)\s+(\S+)", sec)
        assert listed == _rtl_ports(rtl / f"{module}.sv", module), (key, sec)


def test_replay_gives_combinational_and_pipelined_cells(capsys):
    out = _out(capsys, "harness", "describe", "replay")
    comb = _section(out, "`mul_exact`")
    pipe = _section(out, "`mul_exact_p2`")
    assert "in_valid" not in comb and "in_valid" in pipe and "clk" in pipe


def test_operator_names_its_optional_write_port(capsys):
    out = _out(capsys, "harness", "describe", "operator")
    for port in ("wr_valid", "wr_ready", "wr_addr", "wr_beats", "wr_data", "wr_dlast",
                 "wr_pending"):
        assert port in out, port


def test_stream_lists_its_clock_and_the_cfg_w_range(capsys):
    """Review notes: CLK_MHZ is settable (in the harness's PARAMS) though no header macro
    carries it, and CFG_W's range (1..64, the config's check) was not stated."""
    from agentsparse.harness.stream.model import config

    out = _out(capsys, "harness", "describe", "stream")
    assert re.search(rf"CLK_MHZ\s+{config.PARAMS['CLK_MHZ']}", out), out
    with pytest.raises(ValueError, match="1..64"):
        config.params({"CFG_W": 65})
    assert "CFG_W" in out and "1..64" in out
