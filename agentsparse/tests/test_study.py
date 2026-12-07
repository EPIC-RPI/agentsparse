import json

import pytest

from agentsparse import cli, study


def make(tmp_path, toml, params="PARAMS = {'K': 8, 'N_IN': 64}\n"):
    (tmp_path / "study.toml").write_text(toml)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.py").write_text(params)
    return tmp_path


BASE = '[study]\nname = "demo"\ntop = "demo_top"\n'


def test_load_defaults_and_root_search(tmp_path):
    root = make(tmp_path, BASE)
    (root / "hw" / "rtl").mkdir(parents=True)
    st = study.load(root / "hw" / "rtl")
    assert st.root == root.resolve()
    assert (st.name, st.visibility, st.flavor, st.top) == ("demo", "open", "rtl", "demo_top")
    assert st.target["clk_mhz"] == 300 and st.harness["name"] == "none" and st.seam is None
    assert st.style["max_module_statements"] == 120
    assert st.records_path == root.resolve() / "results" / "records.jsonl"


def test_load_rejects_bad_values(tmp_path):
    make(tmp_path, '[study]\nname = "demo"\ntop = "t"\nvisibility = "secret"\n')
    with pytest.raises(study.StudyError, match="visibility"):
        study.load(tmp_path)


def test_missing_study_file(tmp_path):
    with pytest.raises(study.StudyError, match="no study.toml"):
        study.find_root(tmp_path)


def test_params_layers(tmp_path, monkeypatch):
    root = make(tmp_path, BASE)
    assert study.params(root) == {"K": 8, "N_IN": 64}
    (root / "spec.json").write_text(json.dumps({"format": 1, "params": {"K": 16}}))
    assert study.params(root)["K"] == 16
    monkeypatch.setenv("ASP_PARAMS", json.dumps({"K": 32}))
    assert study.params(root)["K"] == 32
    assert study.params(root, {"K": 64})["K"] == 64
    with pytest.raises(study.StudyError, match="does not define"):
        study.params(root, {"NOPE": 1})


def test_parse_sets():
    assert study.parse_sets(["K=32", "W=0x10", "MODE=fast"]) == {"K": 32, "W": 16, "MODE": "fast"}
    with pytest.raises(study.StudyError):
        study.parse_sets(["K"])


def test_cli_without_subpackages_prints_help(capsys):
    assert cli.main([]) == 2
    assert "asp" in capsys.readouterr().out
