"""CLI surfaces that work offline: policies, tasks, validate, compare, new-policy, targets."""

import json
from pathlib import Path

import pytest
import torch

from torch_model_injector.cli import main

# Llama-3.2-3B SparQ result documents (wikitext and RULER SQuAD, 2026-09, scored in the
# model dtype), reduced to the fields compare reads: tests/data/compare/
RESULTS = Path(__file__).resolve().parent / "data" / "compare"
SCHEMAS = Path(__file__).resolve().parent.parent / "docs" / "schemas"


def run(capsys, *argv):
    main(list(argv))
    return capsys.readouterr().out


def test_policies_json_lists_builtins_with_fields(capsys):
    out = json.loads(run(capsys, "policies", "--json"))
    by = {d["name"]: d for d in out}
    assert {"identity", "magnitude_prune", "topk_activation", "identity_attention", "sparq"} <= set(
        by
    )
    assert by["sparq"]["kind"] == "attention"
    assert {p["name"] for p in by["sparq"]["params"]} >= {"r", "k", "gqa", "prefill"}


def test_tasks_json_has_regime_knobs(capsys):
    out = json.loads(run(capsys, "tasks", "--json"))
    wt = next(e for e in out if e["task"] == "wikitext")
    assert "--max-length" in wt["regime"] and isinstance(wt["missing"], list)


def test_validate_good_and_bad(capsys, tmp_path):
    out = run(capsys, "validate", '{"policy":"sparq","config":{"r":8}}')
    assert "spec ok" in out
    f = tmp_path / "spec.json"
    f.write_text(json.dumps([{"policy": "identity"}, {"policy": "sparq"}]))
    out = json.loads(run(capsys, "validate", f"@{f}", "--json"))
    assert out["ok"] and out["kinds"] == ["attention", "module"]
    with pytest.raises(SystemExit) as e:
        run(capsys, "validate", '{"policy":"sparq","config":{"bogus":1}}')
    assert e.value.code == 1
    assert "fields:" in capsys.readouterr().err


def test_compare_markdown_and_baseline_selection(capsys):
    docs = [str(RESULTS / "3b-wt-r32k128.json"), str(RESULTS / "3b-wt-baseline.json")]
    out = run(capsys, "compare", *docs, "--baseline", "3b-wt-baseline")
    lines = out.strip().splitlines()
    assert lines[0].startswith("| run | spec | wikitext/")
    assert any("3b-wt-r32k128" in ln and "+0.6" in ln for ln in lines)
    # no --baseline: the document run without a policy, wherever it stands in the list,
    # and the choice is said on stderr
    out = json.loads(run(capsys, "compare", *docs, "--json"))
    assert out["baseline"] == "3b-wt-baseline"
    assert out["baseline_reason"] == "the only document run without a policy"
    assert out["rows"][0]["delta"]["wikitext/word_perplexity"] > 0.5


def _wt_doc(tmp_path, name, label, spec, **meta):
    doc = json.loads((RESULTS / "3b-wt-r32k128.json").read_text())
    doc["label"], doc["injector"]["spec"] = label, spec
    doc["_run_meta"].update(meta)
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def test_compare_names_the_baseline_it_took(capsys, tmp_path):
    sparq = {"policy": "sparq", "config": {"r": 32, "k": 128}}
    # a label that sorts before "baseline" in a shell glob no longer becomes the baseline
    a = _wt_doc(tmp_path, "008_x.json", "008_x", sparq)
    b = _wt_doc(tmp_path, "baseline.json", "baseline", None)
    main(["compare", a, b])
    cap = capsys.readouterr()
    assert f"baseline baseline ({b}; labelled 'baseline')" in cap.err
    assert "| 008_x |" in cap.out
    # two unlabelled plain runs: the first given, and the message says to choose
    c = _wt_doc(tmp_path, "c.json", "c", None)
    d = _wt_doc(tmp_path, "d.json", "d", None)
    main(["compare", c, d, a])
    err = capsys.readouterr().err
    assert f"baseline c ({c}; first document given (several candidates" in err


def test_compare_warns_on_mixed_scoring_precision_and_context(capsys, tmp_path):
    sparq = {"policy": "sparq", "config": {"r": 32, "k": 128}}
    base = _wt_doc(tmp_path, "baseline.json", "baseline", None, softmax_dtype="float32",
                   max_length=8192)
    old = _wt_doc(tmp_path, "old.json", "old", sparq, max_length=4096)  # no softmax_dtype
    main(["compare", base, old])
    cap = capsys.readouterr()
    assert "warning: rows differ in scoring precision (_run_meta.softmax_dtype): float32: " \
        "baseline; not recorded (scored in the model dtype): old" in cap.err
    assert "warning: rows differ in context length (_run_meta.max_length): 8192: baseline; " \
        "4096: old" in cap.err
    assert cap.out.count("**Warning:**") == 2
    same = _wt_doc(tmp_path, "same.json", "same", sparq, softmax_dtype="float32",
                   max_length=8192)
    main(["compare", base, same])
    cap = capsys.readouterr()
    assert "warning" not in cap.err and "Warning" not in cap.out


def test_new_policy_scaffold_imports_and_registers(capsys, tmp_path):
    pkg = tmp_path / "extpkg"
    out = run(
        capsys,
        "new-policy",
        "demo_attn",
        "--kind",
        "attention",
        "--dir",
        str(pkg),
        "--test-dir",
        str(tmp_path / "tests"),
    )
    assert (pkg / "demo_attn.py").exists() and (tmp_path / "tests" / "test_demo_attn.py").exists()
    assert "entry-points" in out
    ns = {}
    exec(compile((pkg / "demo_attn.py").read_text(), "demo_attn.py", "exec"), ns)  # noqa: S102
    cls = ns["DemoAttn"]
    assert cls.name == "demo_attn" and cls.kind == "attention"
    run(capsys, "new-policy", "demo_mod", "--dir", str(pkg), "--test-dir", str(tmp_path / "tests"))
    ns = {}
    exec(compile((pkg / "demo_mod.py").read_text(), "demo_mod.py", "exec"), ns)  # noqa: S102
    inst = ns["DemoMod"](strength=0.3)
    lin = torch.nn.Linear(4, 4)
    assert inst.forward(lin, torch.ones(2, 4)).shape == (2, 4)
    assert inst.stats()["calls"] == 1
    with pytest.raises(SystemExit):
        run(capsys, "new-policy", "BadName", "--dir", str(pkg))


def test_entry_point_loading_uses_metadata(monkeypatch):
    import importlib.metadata as md

    from torch_model_injector import policies as reg
    from torch_model_injector.policy import Policy

    class Plugin(Policy):
        name = "plugin_from_entry_point"

    class FakeEP:
        name = "plugin_from_entry_point"

        def load(self):
            return Plugin

    class BrokenEP:
        name = "broken"

        def load(self):
            raise ImportError("nope")

    monkeypatch.setattr(reg, "_external_loaded", False)
    monkeypatch.setattr(md, "entry_points", lambda group: [FakeEP(), BrokenEP()])
    with pytest.warns(UserWarning, match="broken"):
        loaded = reg.load_entry_points()
    assert loaded == {"plugin_from_entry_point": Plugin}
    assert reg.get_policy("plugin_from_entry_point") is Plugin
    reg.POLICIES.pop("plugin_from_entry_point")


def test_targets_and_match_on_config_built_llama():
    transformers = pytest.importorskip("transformers")
    from torch_model_injector.targets import describe_targets, match_spec

    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with torch.device("meta"):
        model = transformers.LlamaForCausalLM(cfg)
    d = describe_targets(model)
    assert len(d["attention"]) == 2 and d["attention"][0]["kv_heads"] == 2
    assert {e["name"] for e in d["linear"]} >= {"model.layers.0.mlp.down_proj", "lm_head"}
    m = match_spec(
        model,
        [
            {"policy": "sparq", "include": ["model.layers.1.self_attn"]},
            {"policy": "magnitude_prune", "include": ["*down_proj"]},
            {"policy": "identity", "include": ["*down_proj"]},  # already taken by clause 1
        ],
    )
    assert m[0]["matches"] == ["model.layers.1.self_attn"]
    assert len(m[1]["matches"]) == 2 and m[2]["matches"] == []


def test_result_documents_validate_against_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((SCHEMAS / "result.schema.json").read_text())
    doc = json.loads((Path(__file__).parent / "data" / "result_v1_example.json").read_text())
    jsonschema.validate(doc, schema)
    spec_schema = json.loads((SCHEMAS / "policy-spec.schema.json").read_text())
    jsonschema.validate(doc["injector"]["spec"], spec_schema)
    jsonschema.validate([{"policy": "a"}, {"policy": "b", "include": "x*"}], spec_schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"policy": "a", "includes": []}, spec_schema)


def test_eval_reference_spec_must_be_exact(capsys, tmp_path):
    q = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
    f = tmp_path / "ref.json"
    f.write_text(
        json.dumps(
            {
                "format": 1,
                "quant": {"input": q, "weight": q},
                "arithmetic": {"cell": "m:f", "params": {"K": 4}},
            }
        )
    )
    with pytest.raises(SystemExit) as e:
        run(capsys, "eval", "-m", "x", "-t", "wikitext", "--reference-spec", str(f), "--dry-run")
    assert e.value.code == 2
    assert "m:f[K=4]" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(capsys, "eval", "-m", "x", "-t", "wikitext", "--reference-spec", str(tmp_path / "no"))
    assert "--reference-spec" in capsys.readouterr().err
