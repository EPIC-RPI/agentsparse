# Clean model + approx: does a hardware definition of an operation keep the model?

`torch_model_injector/approx_check.py` runs one model twice on the same fixed text, once
with its reference arithmetic (**clean**) and once with one operation replaced at every
site by the definition a hardware unit would follow (**approx**), and reports the
difference at three levels. It is the test paired with integer definitions of the
non-linear operations: an integer law is used only if the model is accurate enough with it.

```bash
# needs the framework's integer goldens: in the public repository, ../agentsparse
PYTHONPATH=.:../agentsparse tmi approx-check \
    -m meta-llama/Llama-3.2-1B --ops rsqrt_fx,silu_asp,actrecip_fx \
    --sequences 16 --seq-len 1024 --out runs/approx/ [--second-mark]
```

(`python -m torch_model_injector.approx_check` takes the same arguments.)

One JSON per model and operation (`<model>__<op>.json`), and one line each on stdout.

## What is compared

- **Per operation**, at every call site, in the approx run: the replaced operation's
  output against the reference operation on the same input (max and RMS absolute and
  relative difference, the share of elements that change at the model's precision; for
  the quantization reciprocal also the share of int8 activation codes that change).
- **Per layer**: the relative RMS difference of every hidden state (`output_hidden_states`:
  the embeddings, each decoder layer's output, the last one after the final norm), approx
  against clean, position 0 (the BOS attention sink) left out.
- **End to end**: teacher-forced log-likelihood of the next token per position, scored in
  float32; the per-sequence mean of the paired difference (approx minus clean), its mean
  and 95 % interval over sequences (t), and the share of positions with the same argmax.

**Pass mark** (fixed in the code as `PASS_NATS`, chosen before any run): the 95 % paired
interval of the mean log-likelihood difference per token lies inside +-0.005 nats, a
perplexity change under 0.5 % either way. Per-operation and per-layer numbers explain a
result; they are not the mark.

**Second mark** (an option, off by default; `--second-mark`, thresholds `--min-greedy`,
`--max-last-layer`): greedy next-token agreement at least 0.970 and the last hidden
state's relative RMS difference (mean over sequences) at most 0.068. The mean-ll mark
lets the saturating `fx_silu` control through on both models; on Llama-3.1-8B-Instruct
the control had greedy agreement 0.96945 and last-layer error 0.06859 (the operations
that pass: 0.987 to 0.988 and 0.017 to 0.021), and the thresholds are those two values
rounded to three decimals toward failing the control (`SECOND_MARK` in the code). They
come from one control on one model: on Llama-3.2-1B the same control (0.977, 0.029)
passes them. The report then carries `second_mark` (thresholds, values, `passes`) and
`passes_both_marks`; `passes` stays the first mark.

## The operations

| `--ops` | Replaced at | Clean | Approx |
|---|---|---|---|
| `rsqrt_fx` | the rsqrt of every RMSNorm (each layer's two and the final norm) | `torch.rsqrt` in fp32 (Hugging Face's forward) | the vendored `fx_rsqrt` law (`fable5_fx.rsqrt_q`): the fp32 input handed over exactly as `m * 2**-p`, the Q30 result rounded to fp32 for the model's multiply |
| `silu_asp` | SiLU in every MLP | `F.silu` in bf16 | our `asp_silu` law: bf16 to Q12 (round half even), the integer law, back to bf16 |
| `silu_fx` | as `silu_asp` (a control) | as above | the vendored `fx_silu` law (saturates at +7.99976) |
| `actrecip_fx` | the reciprocal `127 / absmax` of activation quantization, in every projection of every decoder layer | a W8A8 model (below) with `fl32(127 / absmax)` | the same W8A8 model with `fl32(127 * recip(absmax))`, the reciprocal by the vendored `fx_recip` law |

For `actrecip_fx` both runs are W8A8, because the operation exists only in a quantized
model: weights int8 per output row (`absmax / 127`, round half even), activations int8 per
token by the published checkpoint runtime's law (`docs/W8A8_CHECKPOINT.md` section 2),
exact integer products (`intkernels.int8_matmul`), the epilogue `bf16(s_x * fl32(s_w *
fl32(acc)))`; `lm_head` stays bf16. The weights are re-quantized from the bf16 model, not
the checkpoint's stored codes. The arithmetic is the injector's own fixed-point linear
(`fixed_point.FixedPointLinear` under a shared spec with `law: vllm`, `W8A8_SPEC`), not a
copy: until 2026-11-24 the harness carried its own, which computed `amax / 127` with a
Python int, on CUDA `absmax * fl(1/127)` rather than `fl32(absmax / 127)` (629 of 49,152
outputs of a test projection differed on CUDA, none on CPU); `tests/test_approx_check.py`
checks that the two agree bit for bit on both.

The integer laws come from the hardware framework's goldens
(`agentsparse.harness.lib.model.fable5_fx`, `.asp_silu`), the functions the cells are
bit-exact to: `agentsparse` must be on `PYTHONPATH`. SiLU runs a vectorised copy of its
law and re-checks 512 elements of every call against the scalar golden; rsqrt and the
reciprocal apply the scalar golden to every distinct input. Before the runs,
`self_check` confirms that the replaced forwards in clean mode give the untouched model's
log-likelihoods bit for bit and that the untouched model repeats itself.

## Limits

- One fixed text set (wikitext-2 raw test, the documents joined by blank lines,
  `--sequences` windows of `--seq-len` tokens from the start, each with BOS), teacher
  forcing only; no generation, no task accuracy. The file is
  `EleutherAI/wikitext_document_level`, `wikitext-2-raw-v1/wikitext-2-raw-v1-test.parquet`
  at a pinned revision (`approx_check.TEXT_SET`, recorded in every report as
  `meta.text_set_source`), resolved by `huggingface_hub` (`HF_HOME` applies):
  downloaded once when online, read from the cache only under `HF_HUB_OFFLINE=1`, where a
  missing file stops the run with the `hf download` command that fetches it. Wikitext is
  CC BY-SA 3.0; nothing of it is shipped here.
- One operation replaced at a time; replacing several together is not offered yet.
- The fixed-point formats at the cell's boundary (Q12 for SiLU, an exact mantissa and
  exponent for rsqrt and the reciprocal) are this harness's choice of how a float model
  hands values to the cell; an integer datapath would arrive at them from its own
  formats.
- The second mark's thresholds rest on one control case on one model (above).
