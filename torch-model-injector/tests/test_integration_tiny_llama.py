"""End-to-end on the tiny hub Llama through the Evaluator (needs network; CPU is enough)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("lm_eval")

MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
SCHEMA = Path(__file__).resolve().parent.parent / "docs" / "schemas" / "result.schema.json"


@pytest.mark.network
def test_sweep_loads_once_and_identity_matches_baseline(tmp_path):
    from torch_model_injector.eval.evaluator import Evaluator

    ev = Evaluator(MODEL, device="cpu", dtype="float32", batch_size=4)
    try:
        try:
            ev.prepare(["lambada_openai"])
        except Exception as e:  # offline or hub unreachable
            pytest.skip(f"cannot reach lm-eval task data: {e}")
        from torch_model_injector.spec import SpecError

        with pytest.raises(SpecError, match="matches nothing"):
            ev.prepare(["lambada_openai"], {"policy": "identity", "include": ["nope.*"]})
        assert not ev.loaded  # the check ran on the meta-device skeleton
        docs = ev.sweep(
            ["lambada_openai"],
            [{"policy": "identity_attention"}, {"policy": "sparq", "config": {"r": 2, "k": 4}}],
            limit=3,
            output_dir=tmp_path,
        )
        assert ev.loaded
    finally:
        ev.close()
    assert [d["label"] for d in docs] == ["baseline", "identity_attention", "sparq-r2-k4"]
    assert docs[0]["results"] == docs[1]["results"]  # identity policy == eager baseline
    assert docs[1]["_run_meta"]["attn_implementation"] == "tmi_attention"
    assert docs[2]["injector"]["summary"]["mean_transfer_ratio"] < 1
    assert {p.name for p in tmp_path.glob("*.json")} == {
        "baseline.json",
        "identity_attention.json",
        "sparq-r2-k4.json",
    }
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    for d in docs:
        jsonschema.validate(d, schema)


@pytest.mark.network
def test_calibrate_cli_writes_permutations_the_policy_accepts(tmp_path, capsys):
    """`tmi calibrate` on the tiny hub Llama (CPU), then the permutation file drives a
    grouped SparQ spec through the injector."""
    import torch
    from tmi_studies.sparq import SparQ

    from torch_model_injector.cli import main

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager").eval()
    except Exception as e:  # offline
        pytest.skip(f"cannot load {MODEL}: {e}")
    text = tmp_path / "cal.txt"
    text.write_text(
        "the quick brown fox jumps over the lazy dog " * 40 + "\n\n" + "lorem ipsum " * 200
    )
    out = tmp_path / "perm.json"
    main(
        [
            "calibrate",
            "-m",
            MODEL,
            "-o",
            str(out),
            "--text-file",
            str(text),
            "--docs",
            "2",
            "--r",
            "4",
            "--k",
            "8",
            "--max-length",
            "64",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--grid",
            "2x2,4x1",
            "--report",
            '{"r":4,"k":8,"g":2}',
        ]
    )
    printed = capsys.readouterr().out
    assert "static concentration" in printed and "per-query" in printed
    doc = json.loads(out.read_text())
    d = model.config.head_dim if hasattr(model.config, "head_dim") else 8
    for name, entry in doc["per_target"].items():
        assert name.endswith("self_attn")
        for perm in entry["perm"]:
            assert sorted(perm) == list(range(len(perm)))
    assert doc["summary"]["g2x2"]["freq_permuted"] >= doc["summary"]["g2x2"]["freq_identity"]
    assert set(doc["dynamic"]) == {"r=4,k=8,g=2", "r=4,k=8,g=2,perm"}
    # The file drives a grouped policy through inject; g=1 with the permutation is exact.
    from torch_model_injector import collect_stats, inject, uninject

    ids = tok("a calibration sentence for the tiny model", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        ref = model(ids).logits
    inject(model, SparQ, {"r": d, "k": 1024, "perm": str(out)})
    with torch.no_grad():
        dense = model(ids).logits
    uninject(model)
    torch.testing.assert_close(dense, ref, atol=1e-4, rtol=1e-4)
    inject(model, SparQ, {"r": 4, "k": 8, "g": 2, "perm": str(out), "layout": 2})
    with torch.no_grad():
        model(ids)
    stats = collect_stats(model)
    uninject(model)
    st = next(iter(stats.values()))["stats"]
    assert st["perm"] == str(out) and st["groups"] == 2 and st["hw_bytes_per_position"] > 0


@pytest.mark.network
def test_fixed_point_sweep_records_the_shared_spec(tmp_path):
    from torch_model_injector.eval.evaluator import Evaluator
    from torch_model_injector.fixed_point import load_shared_spec

    spec = tmp_path / "spec.json"
    q = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
    spec.write_text(
        json.dumps({"format": 1, "params": {"K": 8}, "quant": {"input": q, "weight": q}})
    )
    shared = load_shared_spec(spec)
    ev = Evaluator(MODEL, device="cpu", dtype="float32", batch_size=4)
    try:
        try:
            ev.prepare(["lambada_openai"])
        except Exception as e:  # offline or hub unreachable
            pytest.skip(f"cannot reach lm-eval task data: {e}")
        docs = ev.sweep(
            ["lambada_openai"],
            [
                {"policy": "identity", "include": ["*mlp.down_proj"]},
                {"policy": "topk_activation", "include": ["*mlp.down_proj"]},
            ],
            limit=3,
            output_dir=tmp_path / "out",
            shared=shared,
        )
    finally:
        ev.close()
    assert [d["label"] for d in docs] == [
        "baseline",
        "identity-fxp-spec",
        "topk_activation-k8-fxp-spec",
    ]
    fx = docs[2]["injector"]["shared_spec"]
    assert fx["fixed_point"] and fx["params_taken"] == {"k": 8} and fx["targets"]
    assert docs[2]["injector"]["per_target"][fx["targets"][0]]["config"] == {"k": 8}
    assert all(t["calls"] > 0 for t in fx["per_target"].values())
    assert docs[0]["record"]["note"] == "floating-point dense model"
    assert docs[1]["record"]["role"] == "baseline" and docs[2]["record"]["role"] == "candidate"
    assert docs[2]["record"]["artifacts"][0] == str(spec.resolve())
    assert docs[2]["record"]["metrics"]["density"]["value"] <= 8 / 64 + 1e-9
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    for d in docs:
        jsonschema.validate(d, schema)
