"""Golden models, timing sets and the DRAM device model of the mem-ctrl harness (pure
Python)."""

from agentsparse.harness.mem_ctrl.model.test_models import *  # noqa: F403


def test_registered_harness_and_lint_hook():
    from agentsparse import harness
    from agentsparse.harness.mem_ctrl.model import config

    assert "mem-ctrl" in harness.harness_names()
    assert harness.default_baseline("mem-ctrl") == "mc_rd_pass"
    macros = harness.parameter_macros("mem-ctrl")
    assert macros["MC_QUEUE_DEPTH"] == "QUEUE_DEPTH" and macros["MC_T_RCD"] == "T_RCD"
    assert all(f"`define {m} " in config.COMMITTED_HEADER.read_text() for m in macros)


def test_starter_writes_a_read_slot_unit(tmp_path):
    from agentsparse import study
    from agentsparse.harness.mem_ctrl import starter

    (tmp_path / "study.toml").write_text('[study]\nname = "s"\ntop = "x"\n\n[harness]\n'
                                         'name = "none"\n')
    (tmp_path / "walkthrough.md").write_text("# w\n")
    out = starter.init(tmp_path, "my_slot")
    names = sorted(p.split("/")[-1] for p in out["written"])
    assert {"my_slot.sv", "my_slot.py", "test_my_slot.py", "mc_params.svh",
            "harness_points.json"} <= set(names)
    st = study.load(tmp_path)
    assert st.harness["name"] == "mem-ctrl" and st.harness["unit"] == "my_slot"
    rtl = (tmp_path / "hw" / "rtl" / "my_slot.sv").read_text()
    assert "module my_slot" in rtl and "model/my_slot.py::beat" in rtl
    slot = starter.study_slot(tmp_path)
    assert slot["unit"] == "my_slot" and slot["golden"].endswith("my_slot.py::beat")
    assert starter.init(tmp_path, "my_slot")["kept"]  # never overwrites


def test_cli_dispatches_init_to_mem_ctrl(tmp_path, monkeypatch, capsys):
    from agentsparse.cli import build_parser

    (tmp_path / "study.toml").write_text('[study]\nname = "s"\ntop = "x"\n\n[harness]\n'
                                         'name = "mem-ctrl"\n')
    (tmp_path / "walkthrough.md").write_text("# w\n")
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["harness", "init", "u1"])
    assert args.func(args) == 0
    assert (tmp_path / "hw" / "rtl" / "u1.sv").is_file()
    assert "mc_rd_pass" in capsys.readouterr().out


def test_idle_latency_is_ramulators_plus_the_pipeline(p):
    from agentsparse.harness.mem_ctrl.model import config, latency

    assert latency.dram_latency("conflict", p) == p["T_RP"] + p["T_RCD"] + p["T_CL"] + p["T_BL"]
    assert latency.idle_latency("hit", p) == 3 + p["T_CL"] + p["T_BL"] + 4
    q = config.params({"SCHED": "fcfs"})
    assert latency.idle_latency("hit", q) == latency.idle_latency("hit", p) + 1
