"""Log-likelihood precision: lm-eval's default scores in the model dtype; ours in float32.

lm-eval's ``HFLM`` computes ``log_softmax`` in the model dtype unless ``softmax_dtype`` is
given, and sums each window's token log-probabilities in that dtype (``float(logits.sum())``
on a bf16 tensor). The window total is then a bf16 number: steps of 16 to 32 nats for a
window of a few thousand tokens, which put every TinyLlama wikitext word perplexity on a
grid of ~0.0074. These tests run the real ``HFLM`` path on a tiny offline bf16 Llama.
"""

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("lm_eval")
pytest.importorskip("tokenizers")

from torch_model_injector.eval.evaluator import Evaluator  # noqa: E402


def _tiny_lm():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {f"w{i}": i for i in range(1000)}
    vocab["<unk>"] = 1000
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", eos_token="<unk>", bos_token="<unk>"
    )
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=1001,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    text = " ".join(f"w{i}" for i in torch.randint(0, 1000, (700,)).tolist())
    return model, tok, text


def _score(model, tok, text, softmax_dtype: str) -> float:
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM

    ev = Evaluator("unused", softmax_dtype=softmax_dtype)
    lm = HFLM(
        pretrained=model,
        tokenizer=tok,
        batch_size=1,
        max_length=512,
        device="cpu",
        **ev.hflm_scoring_kwargs(),
    )
    req = Instance(request_type="loglikelihood_rolling", doc={}, arguments=(text,), idx=0)
    return lm.loglikelihood_rolling([req], disable_tqdm=True)[0]


def _on_bf16_grid(value: float) -> bool:
    """A sum of bf16 window totals (512 tokens ~ -3500, 188 tokens ~ -1300): bf16 steps
    there are 16 and 8, so the total is a multiple of 8."""
    return value % 8 == 0


def test_model_dtype_scoring_quantizes_and_float32_does_not():
    model, tok, text = _tiny_lm()
    old, new = _score(model, tok, text, "model"), _score(model, tok, text, "float32")
    assert _on_bf16_grid(old)  # e.g. -4840.0
    assert not _on_bf16_grid(new)  # e.g. -4842.61
    with torch.no_grad():  # a small change to one weight of the bf16 model
        model.model.layers[0].mlp.down_proj.weight[0, 0] += 0.01
    old2, new2 = _score(model, tok, text, "model"), _score(model, tok, text, "float32")
    assert old2 == old  # invisible to the default path: below one grid step
    assert new2 != new and abs(new2 - new) < 1.0  # resolved by the float32 path
    f64 = _score(model, tok, text, "float64")
    assert abs(f64 - new2) < 1e-2  # float32 sums of a 512-token window are accurate


def test_evaluator_defaults_to_float32_and_refuses_unknown():
    ev = Evaluator("m")
    assert ev.softmax_dtype == "float32"
    assert ev.hflm_scoring_kwargs() == {"softmax_dtype": "float32"}
    assert Evaluator("m", softmax_dtype="model").hflm_scoring_kwargs() == {}
    with pytest.raises(ValueError, match="softmax_dtype"):
        Evaluator("m", softmax_dtype="bfloat16")


def test_evaluator_refuses_an_lm_eval_that_ignores_softmax_dtype(monkeypatch):
    import lm_eval.models.huggingface as hf

    class OldHFLM:  # an lm-eval without the option: accepts and drops the keyword
        def __init__(self, **kwargs):
            self.model = None

    monkeypatch.setattr(hf, "HFLM", OldHFLM)
    with pytest.raises(RuntimeError, match="softmax_dtype"):
        Evaluator("m", device="cpu").lm  # noqa: B018
