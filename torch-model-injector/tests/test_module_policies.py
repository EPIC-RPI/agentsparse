"""Module-policy surfaces: out-of-tree loading, topk_activation's hardware vocabulary,
discovered compare columns, summable stats, and hwcost's refusal of unrelated results."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from torch_model_injector import collect_stats, inject, summarize, uninject
from torch_model_injector import policies as reg
from torch_model_injector.cli import main
from torch_model_injector.eval.compare import compare, discover_columns, markdown
from torch_model_injector.policies import TopKActivation, get_policy, load_policy_path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "tests" / "data" / "compare"  # reduced Llama-3.2-3B SparQ documents

OUT_OF_TREE = '''
from torch_model_injector.policy import Policy


class HalveInput(Policy):
    """Scales a Linear's input by 0.5 (a test policy living outside the package)."""

    name = "halve_input_ext"
    headline_stats = ("calls",)

    def __init__(self, factor: float = 0.5) -> None:
        super().__init__(factor=factor)
        self.factor, self._calls = factor, 0

    def forward(self, module, x):
        self._calls += 1
        return module(x * self.factor)

    def stats(self):
        return {"calls": self._calls, "factor": self.factor}
'''


def run(capsys, *argv):
    main(list(argv))
    return capsys.readouterr().out


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(reg, "POLICIES", dict(reg.POLICIES))
    monkeypatch.setattr(reg, "_loaded_paths", {})
    monkeypatch.setattr(reg, "_env_loaded", False)
    saved = set(sys.modules)
    yield
    for name in set(sys.modules) - saved:
        if name.startswith(("ext_", "halve", "plugdir", "demo_")):
            sys.modules.pop(name, None)


def test_policy_path_file_and_cli(tmp_path, capsys, clean_registry):
    f = tmp_path / "ext_halve.py"
    f.write_text(OUT_OF_TREE)
    with pytest.raises(SystemExit):
        run(capsys, "validate", '{"policy": "halve_input_ext"}')
    assert "--policy-path" in capsys.readouterr().err
    out = json.loads(run(capsys, "policies", "--json", "--policy-path", str(f)))
    assert "halve_input_ext" in {d["name"] for d in out}
    out = run(capsys, "validate", '{"policy": "halve_input_ext", "config": {"factor": 0.25}}')
    assert "spec ok" in out
    assert load_policy_path(f) == ["halve_input_ext"]  # idempotent per path
    cls = get_policy("halve_input_ext")
    model = nn.Sequential(nn.Linear(4, 4))
    inject(model, cls, include=["0"])
    model(torch.ones(1, 4))
    assert collect_stats(model)["0"]["headline"] == ["calls"]
    uninject(model)


def test_policy_path_env_and_directory(tmp_path, monkeypatch, clean_registry):
    d = tmp_path / "plugdir_pkg"
    d.mkdir()
    (d / "ext_mod.py").write_text(OUT_OF_TREE)
    (d / "test_ignored.py").write_text("raise RuntimeError('test files are not imported')\n")
    monkeypatch.setenv("TMI_POLICY_PATH", str(d))
    assert get_policy("halve_input_ext").__module__ == "ext_mod"


def test_policy_path_refuses_module_name_clash(tmp_path, clean_registry):
    f = tmp_path / "json.py"
    f.write_text(OUT_OF_TREE)
    with pytest.raises(ImportError, match="rename the file"):
        load_policy_path(f)


def test_new_policy_out_of_tree_stub_passes_without_install(tmp_path, capsys, clean_registry):
    pkg, tests = tmp_path / "demo_pkg", tmp_path / "tests"
    out = run(capsys, "new-policy", "demo_scaled", "--dir", str(pkg), "--test-dir", str(tests))
    assert "--policy-path" in out
    out = json.loads(run(capsys, "policies", "--json", "--policy-path", str(pkg)))
    assert "demo_scaled" in {d["name"] for d in out}
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("TMI_POLICY_PATH", None)
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tests)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "2 passed" in res.stdout


def test_topk_activation_k_keep_and_bytes():
    with pytest.raises(ValueError, match="not both"):
        TopKActivation(keep=0.5, k=4)
    with pytest.raises(ValueError, match="positive integer"):
        TopKActivation(k=0)
    assert TopKActivation().config == {"keep": 0.5}  # historical default, recorded
    assert TopKActivation(keep=0.25).config == {"keep": 0.25}
    lin = nn.Linear(16, 3, bias=False)
    for cfg, cols in (({"k": 4}, 4), ({"keep": 0.25}, 4), ({"k": 99}, 16)):
        model = nn.Sequential(lin)
        inject(model, TopKActivation, cfg, include=["0"])
        x = torch.randn(2, 5, 16)
        y = model(x)
        assert y.shape == (2, 5, 3)
        st = collect_stats(model)["0"]
        s = st["stats"]
        assert s["columns_read"] == cols and s["vectors"] == 10
        assert s["weight_bytes_read_per_vector"] == cols * 3  # int8 default
        assert s["weight_bytes_read"] == cols * 3 * 10 and s["weight_bytes_dense"] == 16 * 3 * 10
        assert s["achieved_activation_density"] == pytest.approx(cols / 16)
        assert st["summable"] == ["vectors", "weight_bytes_read", "weight_bytes_dense"]
        uninject(model)
    low = TopKActivation(k=2, tie="low_index")
    assert low.config == {"k": 2, "tie": "low_index"}
    tied = torch.tensor([[1.0, 3.0, -3.0, 3.0, 0.5]])
    assert low.select(tied).tolist() == [[1, 2]]  # three tied at |3|: lowest two indices
    with pytest.raises(ValueError, match="tie"):
        TopKActivation(tie="random")
    pol = TopKActivation(k=4, weight_bits=4)
    pol.attach("x", lin)
    sel = pol.extras(lin, torch.randn(3, 16))["selected"]
    assert sel.shape == (3, 4) and torch.all(sel[:, 1:] > sel[:, :-1])
    pol.forward(lin, torch.randn(1, 16))
    assert pol.stats()["weight_bytes_read_per_vector"] == 4 * 3 * 0.5


def test_summarize_totals_only_declared_stats():
    model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2))
    inject(model, TopKActivation, {"k": 2})
    model(torch.randn(3, 8))
    agg = summarize(collect_stats(model))
    uninject(model)
    assert agg["total_weight_bytes_read"] == 3 * (2 * 4 + 2 * 2)
    assert "total_weight_bytes_read_per_vector" not in agg  # a rate: no total
    assert "mean_weight_bytes_read_per_vector" in agg


def _doc(label, per_target, summary, results=None):
    return {
        "label": label,
        "results": results or {"wikitext": {"word_perplexity,none": 15.0}},
        "injector": {"spec": None, "summary": summary, "per_target": per_target},
        "_run_meta": {"model": "m", "max_length": 2048, "attn_implementation": "eager"},
    }


def test_compare_discovers_columns_for_any_policy(capsys, tmp_path):
    base = _doc("baseline", {}, {"targets": 0, "weighting": {}})
    topk = _doc(
        "topk",
        {
            "a": {
                "policy": "topk_activation",
                "kind": "module",
                "config": {"k": 4},
                "stats": {},
                "summable": ["weight_bytes_read"],
                "headline": ["achieved_activation_density", "columns_read", "weight_bytes_read"],
            }
        },
        {
            "targets": 1,
            "mean_k": 4,
            "mean_calls": 3,
            "mean_achieved_activation_density": 0.25,
            "mean_columns_read": 4.0,
            "total_weight_bytes_read": 120.0,
            "mean_weight_bytes_read": 120.0,
        },
    )
    legacy = _doc(  # an out-of-tree policy that declares nothing
        "ext",
        {"a": {"policy": "colsel", "kind": "module", "config": {"k": 4}, "stats": {}}},
        {"targets": 1, "mean_k": 4, "mean_calls": 3, "mean_columns_read_per_row": 4.0},
    )
    assert discover_columns([base, topk]) == [
        "mean_achieved_activation_density",
        "mean_columns_read",
        "total_weight_bytes_read",
    ]
    assert discover_columns([base, legacy]) == ["mean_columns_read_per_row"]
    cmp = compare([base, topk, legacy])
    assert "mean_columns_read_per_row" in cmp["stat_keys"] and "mean_k" not in cmp["stat_keys"]
    md = markdown(cmp)
    assert "columns read" in md and "weight bytes read" in md
    assert compare([base, topk], columns=["k"])["stat_keys"] == ["mean_k"]
    assert "mean_calls" in compare([base, topk], columns="all")["stat_keys"]
    with pytest.raises(KeyError, match="available"):
        compare([base, topk], columns=["nope"])
    paths = []
    for d in (base, topk):
        p = tmp_path / f"{d['label']}.json"
        p.write_text(json.dumps(d))
        paths.append(str(p))
    out = run(capsys, "compare", *paths, "--columns", "calls,columns_read")
    assert out.splitlines()[0].endswith("| calls | columns read | max_len | attn |")
    with pytest.raises(SystemExit):
        run(capsys, "compare", *paths, "--columns", "nope")


def test_compare_on_old_sparq_docs_keeps_its_columns():
    docs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("3b-wt-*.json"))]
    from torch_model_injector.eval.compare import STAT_COLUMNS

    old_rule = [k for k, _ in STAT_COLUMNS if any(d["injector"]["summary"].get(k) for d in docs)]
    assert discover_columns(docs) == old_rule and old_rule[0] == "mean_transfer_ratio"


def test_hwcost_refuses_unrelated_results(tmp_path, capsys):
    doc = _doc(
        "topk",
        {"a": {"policy": "topk_activation", "kind": "module", "config": {}, "stats": {}}},
        {"targets": 1},
    )
    (tmp_path / "topk.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as e:
        run(capsys, "hwcost", "--results", str(tmp_path))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "supported policies: ['sparq']" in err and "topk_activation" in err
    # a directory with a sparq document is read: its measured beats per row replace the
    # worst case of the row-major layout for its channel grouping
    sparq = _doc(
        "g16",
        {"a": {"policy": "sparq", "kind": "attention", "config": {}, "stats": {}}},
        {"targets": 1, "mean_hw_step1_beats_per_row": 1.5},
    )
    sparq["injector"]["spec"] = {"policy": "sparq", "config": {"r": 32, "k": 256, "g": 16}}
    good = tmp_path / "sparq"
    good.mkdir()
    (good / "g16.json").write_text(json.dumps(sparq))
    out = run(capsys, "hwcost", "--results", str(good))
    assert "| point |" in out.splitlines()[0]
    assert "measured (g=16,groups=2)" in out
