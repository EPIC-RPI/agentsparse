"""``asp regress --through golden``: a skipped golden test is named with its reason on the
step line, the verdict and the record, and runs again with the injector's interpreter
when the site names one (``injector_python`` / ``$ASP_INJECTOR_PYTHON``)."""

from __future__ import annotations

import json
import sys

from test_flow import study  # noqa: F401  (fixture)

from agentsparse import guide, results
from agentsparse.flow import regress

SKIPPING = '''import pytest


def test_agrees_with_the_policy():
    pytest.importorskip("a_module_nobody_has")
'''


def test_skip_is_named_and_recorded(study, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ASP_INJECTOR_PYTHON", raising=False)
    monkeypatch.setattr(regress, "injector_python", lambda: None)
    (study / "model" / "test_agree.py").write_text(SKIPPING)
    lines: list[str] = []
    out = regress.Run(study, through="golden", echo=lines.append).run()
    golden = next(s for s in out["steps"] if s["name"] == "golden")
    # the step line says PARTIAL, not ok: a skipped test checked nothing
    assert out["ok"] and golden["status"] == "partial"
    assert any("golden" in ln and "PARTIAL" in ln for ln in lines)
    assert "1 skipped: model/test_agree.py::test_agrees_with_the_policy (could not import " \
           "'a_module_nobody_has'" in golden["detail"]
    assert lines[-1].startswith("REGRESS PASSED WITH GAPS") and "golden 1 test(s) SKIPPED" \
        in lines[-1]
    rec = results.load(study)[-1]
    assert rec["metrics"]["skipped"]["value"] == 1 and rec["metrics"]["tests"]["value"] == 2
    skips = json.loads(rec["tools"]["skipped_tests"])
    assert skips[0]["test"] == "model/test_agree.py::test_agrees_with_the_policy"
    # asp next reads it back as an open item
    state = guide.read(study, lint=False)
    assert state.golden_skips and state.golden_skips[0][0].endswith("test_agrees_with_the_policy")


def test_skipped_test_runs_with_the_injector_interpreter(study, monkeypatch, tmp_path):  # noqa: F811
    # the "injector's environment": this interpreter with the missing module importable
    (tmp_path / "extra").mkdir()
    (tmp_path / "extra" / "a_module_nobody_has.py").write_text("X = 1\n")
    wrapper = tmp_path / "inj_python"
    wrapper.write_text(f"#!/bin/sh\nPYTHONPATH={tmp_path / 'extra'}:$PYTHONPATH exec "
                       f"{sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setenv("ASP_INJECTOR_PYTHON", str(wrapper))
    (study / "model" / "test_agree.py").write_text(SKIPPING)
    lines: list[str] = []
    out = regress.Run(study, through="golden", echo=lines.append).run()
    golden = next(s for s in out["steps"] if s["name"] == "golden")
    assert out["ok"] and "2 passed, 0 failed" in golden["detail"]
    assert "with the injector's interpreter" in golden["detail"]
    assert lines[-1].startswith("REGRESS PASSED (")
    rec = results.load(study)[-1]
    assert rec["metrics"]["passed"]["value"] == 2 and "skipped" not in rec["metrics"]
    assert rec["tools"]["injector_python"] == sys.version.split()[0]


def test_failing_rerun_fails_the_step(study, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "extra").mkdir()
    (tmp_path / "extra" / "a_module_nobody_has.py").write_text("X = 1\n")
    wrapper = tmp_path / "inj_python"
    wrapper.write_text(f"#!/bin/sh\nPYTHONPATH={tmp_path / 'extra'}:$PYTHONPATH exec "
                       f"{sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setenv("ASP_INJECTOR_PYTHON", str(wrapper))
    (study / "model" / "test_agree.py").write_text(SKIPPING + "    assert False\n")
    out = regress.Run(study, through="golden", echo=None).run()
    assert not out["ok"] and out["failed_step"] == "golden"
    assert results.load(study)[-1]["ok"] is False


def test_a_declared_environment_gap_is_named_but_no_gap(study, monkeypatch):  # noqa: F811
    """A golden test the hardware env can never run (no torch) made every regression
    PASSED WITH GAPS, so a new gap would not stand out. Declared in study.toml [golden]
    expected_skips it is named on the step and verdict lines and in the record, the
    verdict is PASSED, asp next drops it; any other skip is still a gap."""
    monkeypatch.delenv("ASP_INJECTOR_PYTHON", raising=False)
    monkeypatch.setattr(regress, "injector_python", lambda: None)
    (study / "model" / "test_agree.py").write_text(
        SKIPPING + "\n\ndef test_other():\n    pytest.importorskip('another_missing')\n")
    toml = study / "study.toml"
    toml.write_text(toml.read_text() + '\n[golden]\nexpected_skips = { '
                    '"model/test_agree.py::test_agrees_with_the_policy" = "needs torch" }\n')
    lines: list[str] = []
    out = regress.Run(study, through="golden", echo=lines.append).run()
    golden = next(s for s in out["steps"] if s["name"] == "golden")
    assert golden["status"] == "partial"  # test_other is not declared: still a gap
    assert "1 skipped: model/test_agree.py::test_other" in golden["detail"]
    assert "1 skipped as declared in study.toml [golden] expected_skips: " \
        "model/test_agree.py::test_agrees_with_the_policy (needs torch)" in golden["detail"]
    assert "injector_python" in golden["detail"]  # how to run them on this host
    assert lines[-1].startswith("REGRESS PASSED WITH GAPS")
    (study / "model" / "test_agree.py").write_text(SKIPPING)
    lines.clear()
    out = regress.Run(study, through="golden", echo=lines.append).run()
    golden = next(s for s in out["steps"] if s["name"] == "golden")
    assert golden["status"] == "pass" and out["gaps"] == []
    assert lines[-1].startswith("REGRESS PASSED (") and \
        "expected environment gaps: golden 1 test(s) skipped as declared" in lines[-1]
    rec = results.load(study)[-1]
    assert rec["metrics"]["skipped"]["value"] == 1
    assert json.loads(rec["tools"]["expected_skips"]) == [
        "model/test_agree.py::test_agrees_with_the_policy"]
    assert guide.read(study, lint=False).golden_skips == []


def test_an_hls_step_without_generated_rtl_because_vitis_is_absent_is_skipped(tmp_path,
                                                                              monkeypatch):
    """A fresh hls study on a host without Vitis HLS: sim_c PARTIAL, hls SKIPPED, then
    sim_rtl FAILED with "no generated RTL" and the regression ended REGRESS FAILED. Its
    input is missing only because the vendor tool was skipped: a gap, never a failure."""
    from agentsparse.flow import hls, rtl
    from agentsparse.hwtools import site

    root = tmp_path / "g"
    for d in ("model", "hw/hls/gen", "hw/rtl", "tb/hls"):
        (root / d).mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "g"\nflavor = "hls"\ntop = "pt"\n'
                                     '[target]\nclk_mhz = 300\npart = "xcu280-fsvh2892-2L-e"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"G": 4}\n\n\ndef derive(p):\n    return {}\n')
    (root / "hw" / "rtl" / "pt.sv").write_text("module pt; endmodule\n")  # a wrapper
    (root / "tb" / "pt").mkdir(parents=True)
    (root / "tb" / "pt" / "test_pt.py").write_text("")
    monkeypatch.setattr(hls, "gen_vectors", lambda r, v, out: {"ok": True, "cases": [],
                                                                "dir": str(out)})
    monkeypatch.setattr(hls, "portable", lambda *a, **k: {"ok": False, "skipped": True})
    monkeypatch.setattr(hls, "vitis", lambda *a, **k: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True, "missing": []})
    monkeypatch.setattr(site, "tool_path", lambda name: None)
    out = regress.Run(root, through="sim_rtl", only=["sim_c", "hls", "sim_rtl"],
                      record=False, echo=None).run()
    st = {s["name"]: (s["status"], s["detail"]) for s in out["steps"]}
    assert st["hls"][0] == "skip" and st["sim_rtl"][0] == "skip", st
    assert "Vitis HLS not available" in st["sim_rtl"][1]
    assert "no generated RTL" in st["sim_rtl"][1]
    assert out["ok"] and "sim_rtl SKIPPED" in out["gaps"]


def _hls_with_rtl(tmp_path, monkeypatch, vitis):
    """An hls study whose generated RTL was exported (test_stall_step.make), a wrapper and
    a bench, Vitis replaced by ``vitis``."""
    from test_stall_step import make

    from agentsparse.flow import hls, rtl
    from agentsparse.hwtools import site

    root = make(tmp_path, "cn_pair_deep")
    (root / "hw" / "rtl").mkdir(parents=True, exist_ok=True)
    (root / "hw" / "rtl" / "pt.sv").write_text("module pt; endmodule\n")
    (root / "tb" / "pt").mkdir(parents=True)
    (root / "tb" / "pt" / "test_pt.py").write_text("")
    monkeypatch.setattr(hls, "gen_vectors", lambda r, v, out: {"ok": True, "cases": [],
                                                                "dir": str(out)})
    monkeypatch.setattr(hls, "portable", lambda *a, **k: {"ok": False, "skipped": True})
    monkeypatch.setattr(hls, "vitis", lambda *a, **k: vitis)
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True, "missing": []})
    monkeypatch.setattr(site, "tool_path", lambda name: None)
    return root


def _sim_rtl(root):
    out = regress.Run(root, through="sim_rtl", only=["sim_c", "sim_rtl"], record=False,
                      echo=None).run()
    return {s["name"]: (s["status"], s["detail"]) for s in out["steps"]}["sim_rtl"]


def test_a_generated_file_edited_by_hand_fails_even_when_vitis_is_absent(tmp_path,
                                                                          monkeypatch):
    """The skip is only for RTL absent or stale because the tool was skipped: an edited
    generated file is no gap."""
    from agentsparse.flow import hls

    root = _hls_with_rtl(tmp_path, monkeypatch, {"ok": False, "skipped": True})
    gen = next(hls.rtl_dir(root / "build" / "default").glob("*.v"))
    gen.write_text(gen.read_text() + "// edited\n")
    status, detail = _sim_rtl(root)
    assert status == "fail" and "was changed or removed after generation" in detail


def test_missing_generated_rtl_fails_when_vitis_ran(tmp_path, monkeypatch):
    """Vitis ran in this run (not skipped) and no generated RTL is there: a failure."""
    root = _hls_with_rtl(tmp_path, monkeypatch, {"ok": False, "csim": {"ok": True, "cases": 1},
                                                 "log": str(tmp_path / "v.log"), "tools": {}})
    import shutil

    from agentsparse.flow import hls

    shutil.rmtree(hls.rtl_dir(root / "build" / "default"))
    status, detail = _sim_rtl(root)
    assert status == "fail" and "no generated RTL" in detail
