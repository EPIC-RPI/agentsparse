"""The framework pin's warn mode and imports judged by the framework that ran."""

from __future__ import annotations

import pytest

from agentsparse import results
from agentsparse import study as study_mod
from agentsparse.bridge import evidence
from agentsparse.results import records as rec_mod


def _study(tmp_path, extra=""):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "b"\ntop = "t"\nframework = "1111111"\n'
                                     + extra)
    return root


def test_warn_mode_keeps_a_record_off_the_pin_and_marks_it(tmp_path, capsys):
    root = _study(tmp_path, 'framework_pin = "warn"\n')
    st = study_mod.load(root)
    assert rec_mod.pin_mode(st) == "warn"
    assert "framework_off_pin" in rec_mod.framework_pin(st, "0.2.0.dev0+2222222")
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    rec["source"]["package"] = "0.2.0.dev0+2222222"
    results.append(root, rec)
    rec2 = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 2})
    rec2["source"]["package"] = "0.2.0.dev0+2222222"
    results.append(root, rec2)
    rows = results.load(root)
    assert [r["tools"]["framework_off_pin"] for r in rows] == ["0.2.0.dev0+2222222"] * 2
    assert {r["tools"]["framework_pin"] for r in rows} == {"1111111"}
    assert capsys.readouterr().err.count("WARNING") == 1  # once per file and framework
    on = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 3})
    on["source"]["package"] = "0.2.0.dev0+1111111"
    results.append(root, on)
    assert "framework_off_pin" not in results.load(root)[-1].get("tools", {})


def test_an_unknown_mode_refuses_as_before(tmp_path):
    root = _study(tmp_path, 'framework_pin = "sometimes"\n')
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    rec["source"]["package"] = "0.2.0.dev0+2222222"
    with pytest.raises(results.RecordError, match="pins"):
        results.append(root, rec)


def test_an_import_is_judged_by_the_framework_that_ran_it(tmp_path):
    """A card run on the pinned framework, imported after the framework moved, is not
    refused (it named the framework of its run); one that ran elsewhere is."""
    root = _study(tmp_path)
    prov = evidence.injector_provenance({"_run_meta": {"agentsparse": "0.2.0.dev0+1111111",
                                                       "torch_model_injector_commit": "abc"}})
    assert prov["framework_ran"] == "0.2.0.dev0+1111111"
    rec = results.record(root, link="accuracy", tier="eval", metrics={"ll": (-3.5, "nats")},
                         tools=prov)
    rec["source"]["package"] = "0.2.0.dev0+9999999"  # the importer's framework
    results.append(root, rec)
    other = results.record(root, link="accuracy", tier="eval", metrics={"ll": (-3.5, "nats")},
                           tools={"framework_ran": "0.2.0.dev0+2222222"})
    other["source"]["package"] = "0.2.0.dev0+1111111"
    with pytest.raises(results.RecordError, match="pins"):
        results.append(root, other)
    moved = evidence.injector_provenance({"_run_meta": {
        "agentsparse": "0.2.0.dev0+1111111", "agentsparse_at_end": "0.2.0.dev0+3333333"}})
    assert moved["framework_ran_at_end"] == "0.2.0.dev0+3333333"
    rec3 = results.record(root, link="accuracy", tier="eval", metrics={"ll": (-3.5, "nats")},
                          tools=moved)
    with pytest.raises(results.RecordError, match="pins"):
        results.append(root, rec3)  # the framework moved during the run
