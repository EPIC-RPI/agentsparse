"""What a finished v++ link keeps: the routed checkpoint, the reports
and the instance names, and nothing else of its temporary directory. v++ deletes ``_x``
after a successful link without ``--save-temps`` (the X4 link kept no checkpoint); with
it, ``_x`` is about 1 GB, of which the readings need about a quarter."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.hwtools import linkkeep

IMPL = "_x/link/vivado/vpl/prj/prj.runs/impl_1"


def _link(tmp_path: Path) -> Path:
    b = tmp_path / "build"
    files = {f"{IMPL}/level0_wrapper_routed.dcp": 5000, f"{IMPL}/runme.log": 300,
             f"{IMPL}/level0_wrapper_timing_summary_routed.rpt": 200,
             f"{IMPL}/full_util_routed.rpt": 100, f"{IMPL}/clockInfo.txt": 10,
             f"{IMPL}/level0_i_ulp_my_rm_partial.bit": 9000, f"{IMPL}/place_design.pb": 700,
             f"{IMPL}/hw_bb_locked_timing_summary_routed.rpx": 800,
             "_x/link/vivado/vpl/prj/prj.runs/ulp_k_1_0_synth_1/k.dcp": 4000,
             "_x/link/vivado/vpl/.local/hw_platform/hw_bb_locked.dcp": 6000,
             "_x/link/vivado/vpl/vivado.log": 50, "_x/link/int/xclbin_orig.xml": 40,
             "_x/link/int/cf2sw.rtd": 900, "_x/reports/link/x.txt": 30}
    for rel, n in files.items():
        f = b / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * n)
    (b / "_x" / "link" / "vivado" / "vpl" / "lnk").symlink_to(b / IMPL)
    return b


def test_prune_keeps_the_checkpoint_reports_and_names(tmp_path):
    b = _link(tmp_path)
    dry = linkkeep.prune(b, dry_run=True)
    assert dry["dry_run"] and (b / IMPL / "place_design.pb").exists()
    res = linkkeep.prune(b)
    kept = sorted(res["kept"])
    assert kept == sorted([f"{IMPL}/level0_wrapper_routed.dcp", f"{IMPL}/runme.log",
                           f"{IMPL}/level0_wrapper_timing_summary_routed.rpt",
                           f"{IMPL}/full_util_routed.rpt", f"{IMPL}/clockInfo.txt",
                           "_x/link/vivado/vpl/vivado.log", "_x/link/int/xclbin_orig.xml"])
    assert res["kept_bytes"] == 5000 + 300 + 200 + 100 + 10 + 50 + 40
    assert res["deleted_bytes"] == 9000 + 700 + 800 + 4000 + 6000 + 900 + 30
    left = sorted(str(p.relative_to(b)) for p in b.rglob("*") if p.is_file())
    assert left == sorted([*kept, "_x/KEPT.txt"])
    assert not (b / "_x" / "link" / "vivado" / "vpl" / ".local").exists()  # empty dirs go
    assert "deleted 7 files" in linkkeep.summary(res)
    again = linkkeep.prune(b)  # nothing more to delete
    assert again["deleted_files"] == 0 and again["kept_files"] == 7


def test_nothing_is_pruned_without_a_routed_checkpoint(tmp_path):
    assert "no " in linkkeep.prune(tmp_path / "none")["skipped"]
    b = _link(tmp_path)
    (b / IMPL / "level0_wrapper_routed.dcp").unlink()
    res = linkkeep.prune(b)
    assert "no routed checkpoint" in res["skipped"]
    assert (b / IMPL / "place_design.pb").exists()


def test_save_temps_is_added_to_a_vpp_link_only():
    cmd, note = linkkeep.with_save_temps(["/opt/v++", "--link", "-o", "a.xclbin"])
    assert cmd[1] == "--save-temps" and "added" in note
    assert linkkeep.with_save_temps(["v++", "-l", "-s"])[1] == ""
    assert "nothing to keep" in linkkeep.with_save_temps(["v++", "-c"])[1]
    cmd, note = linkkeep.with_save_temps(["bash", "link.sh"])
    assert cmd == ["bash", "link.sh"] and "must run with --save-temps" in note


def test_the_deploy_link_script_prunes_after_a_successful_link(tmp_path, monkeypatch):
    from agentsparse.harness.memory_path.fpga import build

    prep = {"build_dir": str(tmp_path), "name": "k", "clk_mhz": 300,
            "xclbin": str(tmp_path / "k.xclbin"), "xo": str(tmp_path / "k.xo")}
    tools = {"vitis_settings": "/x/settings64.sh", "platform": "p"}
    text = build.link_script(prep, tools)
    assert "--save-temps" in text
    prune = text.index("agentsparse.hwtools.linkkeep")
    assert text.index("rc=$?") < prune < text.index("echo $rc > link_exit.txt")
    assert 'if [ "$rc" = 0 ]' in text
    monkeypatch.setenv(linkkeep.ENV, "all")
    assert "agentsparse.hwtools.linkkeep" not in build.link_script(prep, tools)


def test_asp_slots_run_keeps_an_outside_link(tmp_path, isolated_slots, capsys):
    from agentsparse import cli

    b = _link(tmp_path)
    assert cli.main(["slots", "run", "--keep-link", str(b), "--", "true"]) == 0
    out = capsys.readouterr().out
    assert "true is not v++" in out and "link temporaries: kept 7 files" in out
    assert not (b / IMPL / "place_design.pb").exists()
    c = _link(tmp_path / "second")
    assert cli.main(["slots", "run", "--keep-link", str(c), "--", "false"]) == 1
    assert "kept whole" in capsys.readouterr().out
    assert (c / IMPL / "place_design.pb").exists()


@pytest.mark.parametrize("arg", ["--dry-run"])
def test_the_module_runs_as_a_command(tmp_path, arg, capsys):
    b = _link(tmp_path)
    assert linkkeep.main([str(b), arg]) == 0
    assert "would delete" in capsys.readouterr().out
    assert linkkeep.main([]) == 2
