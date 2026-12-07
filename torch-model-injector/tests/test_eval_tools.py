"""Compare/label/provenance tools, exercised on small real result documents (no network):
``tests/data/compare/`` holds Llama-3.2-3B SparQ runs (wikitext at 8192 tokens, RULER SQuAD
at 4096; 2026-09, scored in the model dtype) reduced to the fields compare reads."""

import json
from pathlib import Path

import pytest

from torch_model_injector.eval.compare import compare, load_docs, markdown, metrics_of
from torch_model_injector.eval.evaluator import SCHEMA_VERSION, label_for
from torch_model_injector.provenance import provenance
from torch_model_injector.spec import parse_spec

RESULTS = Path(__file__).resolve().parent / "data" / "compare"


def test_label_for_specs():
    assert label_for(None) == "baseline"
    assert label_for(parse_spec({"policy": "sparq", "config": {"r": 32, "k": 128}})) == (
        "sparq-r32-k128"
    )
    assert label_for(parse_spec({"policy": "sparq", "config": {"compensate": False}})) == (
        "sparq-nocompensate"
    )
    composite = parse_spec([{"policy": "identity", "include": ["fc1"]}, {"policy": "sparq"}])
    assert label_for(composite) == "identity+sparq"


def test_compare_reproduces_s3_wikitext_table():
    paths = sorted(RESULTS.glob("3b-wt-*.json"))
    base = next(p for p in paths if p.name.endswith("baseline.json"))
    docs = load_docs([base] + [p for p in paths if p != base])
    cmp = compare(docs)
    assert cmp["baseline"] == "3b-wt-baseline"
    assert "wikitext/word_perplexity" in cmp["metrics"]
    rows = {r["label"]: r for r in cmp["rows"]}
    assert rows["3b-wt-baseline"]["delta"]["wikitext/word_perplexity"] == 0
    r32 = rows["3b-wt-r32k128"]
    assert 0.5 < r32["delta"]["wikitext/word_perplexity"] < 0.7
    assert r32["spec"].startswith("sparq(r=32, k=128")
    assert 0.15 < r32["stats"]["mean_transfer_ratio"] < 0.17
    md = markdown(cmp)
    assert md.count("\n") == len(docs) + 1 and "| 3b-wt-r16k64 |" in md


def test_compare_on_qa_docs_uses_sparse_row_stat():
    docs = load_docs(sorted(RESULTS.glob("3b-qa-*.json")))
    cmp = compare(docs)
    assert "mean_transfer_ratio_sparse_rows" in cmp["stat_keys"]
    assert "ruler_qa_squad/4096" in cmp["metrics"]


def test_metrics_of_skips_stderr_and_strings():
    doc = json.loads((RESULTS / "3b-qa-baseline.json").read_text())
    m = metrics_of(doc)
    assert list(m) == ["ruler_qa_squad/4096"]


def test_provenance_fields():
    p = provenance("cpu")
    assert p["torch"] and p["python"] and p["torch_model_injector"]
    assert "transformers" in p and "lm_eval" in p and "gpu" in p


def test_schema_version_constant():
    assert SCHEMA_VERSION == 1


def test_context_warning_on_config_built_llama():
    transformers = pytest.importorskip("transformers")
    from torch_model_injector.eval.evaluator import context_warning, native_context

    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = transformers.LlamaForCausalLM(cfg)
    assert native_context(model) == 2048
    assert context_warning(model, 2048) is None and context_warning(model, None) is None
    assert "exceeds the model's trained context (2048)" in context_warning(model, 4096)
