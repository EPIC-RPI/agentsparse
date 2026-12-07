# A published W8A8 checkpoint as the integer reference

A whole model on the card needs a software model whose arithmetic is integers the
hardware can match bit for bit. For the linear layers of Llama-3.1-8B-Instruct the least
invention is a published checkpoint whose integers are fixed by its authors:
`neuralmagic/Meta-Llama-3.1-8B-Instruct-quantized.w8a8` (hub redirect to
`RedHatAI/...`, revision `024e24cbe4153670f747383ea3265d0fb197c727`, llama3.1 licence).
`torch_model_injector.compressed_checkpoint` loads it with its stored codes, and the
fixed-point path multiplies those codes instead of re-quantizing the float weights.

```bash
# the checkpoint directory (or its hub id, once in the cache) is the model
tmi eval -m /path/to/Meta-Llama-3.1-8B-Instruct-quantized.w8a8 -t TASK \
  --spec '{"policy": "identity", "include": ["model.layers.*"]}' \
  --spec @int8row.json          # quant: input and weight int8 symmetric per_row_absmax
```

No `compressed-tensors` package is needed: the loader reads the safetensors itself.
`tmi eval` loads such a checkpoint without float weights (`float_weights=False`: about 9 GB
on the GPU for the 8B model instead of 23 GB), so it runs on the fixed-point path only and
a float run of it is refused; `load_model(path)` in Python keeps the dequantized float
view `codes * scale` when one is wanted (a weight-only W8A16 model, not the checkpoint's
arithmetic).

## 1. What the checkpoint stores

`config.json` (`quantization_config`): `quant_method: compressed-tensors`,
`format: int-quantized`, one group targeting `Linear`; weights int8, symmetric,
`strategy: channel`, static, `observer: minmax`; input activations int8, symmetric,
`strategy: token`, dynamic; `ignore: [lm_head]`; no output activations, no KV-cache scheme,
no sparsity. `recipe.yaml`: `GPTQModifier` (`scheme: W8A8`, dampening 0.01) only; there is
no SmoothQuant step. Every tensor of the 8B checkpoint, read with
`compressed_checkpoint.inventory` (counts over all 32 layers):

| tensor (per layer) | count | dtype | shape | values |
|---|---|---|---|---|
| `model.embed_tokens.weight` | 1 | bfloat16 | 128256x4096 | float, identical to the bf16 model |
| `input_layernorm.weight`, `post_attention_layernorm.weight` | 32 each | bfloat16 | 4096 | float, identical to the bf16 model |
| `self_attn.q_proj.weight` | 32 | int8 | 4096x4096 | codes -128..127; -128: 21,521 of 536,870,912; rows reaching 127/128: 120,817 of 131,072 |
| `self_attn.k_proj.weight` | 32 | int8 | 1024x4096 | codes -128..127; -128: 5,610 of 134,217,728; rows reaching 127/128: 29,916 of 32,768 |
| `self_attn.v_proj.weight` | 32 | int8 | 1024x4096 | codes -128..127; -128: 5,369 of 134,217,728; rows reaching 127/128: 30,278 of 32,768 |
| `self_attn.o_proj.weight` | 32 | int8 | 4096x4096 | codes -128..127; -128: 28,549 of 536,870,912; rows reaching 127/128: 113,282 of 131,072 |
| `mlp.gate_proj.weight` | 32 | int8 | 14336x4096 | codes -128..127; -128: 79,577 of 1,879,048,192; rows reaching 127/128: 405,086 of 458,752 |
| `mlp.up_proj.weight` | 32 | int8 | 14336x4096 | codes -128..127; -128: 134,140 of 1,879,048,192; rows reaching 127/128: 369,605 of 458,752 |
| `mlp.down_proj.weight` | 32 | int8 | 4096x14336 | codes -128..127; -128: 25,465 of 1,879,048,192; rows reaching 127/128: 99,588 of 131,072 |
| `*.weight_scale` (each of the seven) | 32 each | bfloat16 | out x 1 | 5.2e-05 .. 7.2e-03 |
| `model.norm.weight` | 1 | bfloat16 | 4096 | float, identical to the bf16 model |
| `lm_head.weight` | 1 | bfloat16 | 128256x4096 | float, identical to the bf16 model |

No zero points are stored. Not stored, so computed at run time in float: every
activation scale (per token), RMSNorm, the rotary embedding, attention and its softmax,
SiLU and the gate product, the residual adds, `lm_head`.

How the codes were made (checked against the bf16 weights): the scale is the row's
`absmax / 127.5` rounded to bfloat16 (ratio stored / (absmax/127.5) between 1.000 and
1.0039 on the rows checked) — the compressed-tensors `minmax` observer divides by
`(q_max - q_min) / 2 = 127.5`, so `round(x/s)` reaches -128 for the row minimum. GPTQ then
moved codes: on three layers checked, 83 to 91 % of codes equal `round(w/s)` (largest
move 4), and 82 to 89 % equal what the injector's own int8row re-quantization gives
(`absmax/127`, clamp +-127). Re-deriving does not reproduce the codes; loading them does.

## 2. Arithmetic: the injector against the checkpoint's reference runtime

The reference runtime is vLLM (the model card's accuracy numbers come from vLLM; it was
validated on 0.8.4). Its compressed-tensors W8A8 int8 path
(`CompressedTensorsW8A8Int8` -> `CutlassScaledMMLinearKernel.apply_weights`) is
`ops.scaled_int8_quant` (dynamic, symmetric) then `ops.cutlass_scaled_mm`. Read in the
v0.8.4 source (`csrc/quantization/compressed_tensors/int8_quant_kernels.cu`,
`csrc/cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp`; no fast-math flags in its
CMake):

| step | checkpoint's runtime (vLLM 0.8.4) | injector, law `div` (the law until 2026-11-24) | injector, law `vllm` (the default since 2026-11-24) and what hardware follows |
|---|---|---|---|
| weight codes | stored int8, -128 included | the same stored codes | the stored codes |
| weight scale | stored bf16, widened to fp32 | the same, widened to fp32 | the same |
| activation scale | `s_x = fl32(absmax / 127)` per token | `fl32(absmax / 127)` (tensor division) | the same (one division per token) |
| activation codes | `cvt.rni.sat.s8(x * fl32(127 / absmax))`: one reciprocal per token, a multiply per element, round half even, saturate | `clamp(round_half_even(x / s_x), -127, 127)`: a division per element | vLLM's: `clamp(round_half_even(x * fl32(127 / absmax)), -127, 127)` (the product never reaches 127.5 in magnitude, so the clamp is the saturation) |
| products, sum | int8 x int8, int32 accumulate (exact for K <= 14336) | exact, int64 | exact (int32 is enough) |
| epilogue | `bf16(s_x * fl32(s_w * fl32(acc)))` | `bf16(fl32(acc) * fl32(s_x * s_w))` | vLLM's order `bf16(s_x * fl32(s_w * fl32(acc)))` |
| zero activation vector | scale 0, codes 0 (x * inf = NaN converts to 0) | scale 1, codes 0 | either: the output is 0 both ways |
| tiny activation vector, `0 < absmax < 127 / FLT_MAX` (about 3.7e-37; normal float32 and bf16 reach 1.2e-38) | `127 / absmax` is +inf: nonzero codes saturate to +-127 (their signs), zeros are 0 (NaN converts to 0); scale `fl32(absmax / 127)` | proportional codes `round(x / s_x)` | vLLM's: `r = +inf`, a NaN product is code 0, +-inf saturates (`sharedspec.multiply_codes`; every width, `qmax / FLT_MAX`) |
| fused projections | q/k/v and gate/up fused into one matmul each | separate matmuls | either: per-channel scales make them identical |

What the compressed-tensors library itself does when it simulates the scheme (its
calibration-time and Hugging Face forward path) differs again: activation scale
`absmax / 127.5`, codes clamped to [-128, 127]. vLLM does not follow it. The deployed
numbers are vLLM's; the hardware reference should be vLLM's law.

**Decision (2026-11-24): the injector's linear law follows the reference runtime**, so the
hardware can adopt the checkpoint's 8-bit arithmetic as published. The shared spec names the law (`quant.law`, `sharedspec.LAWS`):
`vllm`, the default, is the right-hand column above for every operand width and both
scale kinds (`fl32(qmax / absmax)` for `qmax = 2**(bits-1) - 1`); `div` is the law before,
kept selectable by name so its documents and records stay reproducible. Weight codes
quantized from float weights are divided under both (the reference has no weight rule).
Every result document records the law (`injector.shared_spec.law`; a document without it
ran `div`), a record's `variant` names any law but `div`
(`identity+fxp-int8row.vllm+exact+stored-codes`; the `div` variants are those written
before) and its note names the law. The NumPy golden is `sharedspec.quantize_array` /
`sharedspec.dequantize_array`; `tests/test_w8a8_law.py` holds hand-checked cases where the
laws differ, and replays the per-layer captures below against vLLM's outputs when
`TMI_W8A8_OPS` names their directory. The int8row records studies made before the change
are the `div` law's; they were kept as they are and are stale against the new default.

## 3. Measured (2026-11-23, RTX A6000, torch 2.14 / transformers 5.16 for the injector, vLLM 0.8.4 / torch 2.6 in its own environment)

**One linear layer at a time, against vLLM's own kernels.** The real inputs of nine
linear layers (layers 0, 15, 31; `q_proj`, `o_proj`, `down_proj`; the first 2,048 tokens of
the first 2WikiMQA prompt, bf16) went through vLLM's `ops.scaled_int8_quant` and
`ops.cutlass_scaled_mm`, called as `CutlassScaledMMLinearKernel.apply_weights` calls them,
and through `FixedPointLinear` with the stored codes:

| layer | tokens x in -> out | activation codes differing (of) | tokens with a differing code | injector outputs differing from vLLM | vLLM codes, injector epilogue | vLLM codes, vLLM epilogue |
|---|---|---|---|---|---|---|
| 0.self_attn.q_proj | 2048 x 4096 -> 4096 | 46 (8,388,608) | 38 | 23,388 | 48 | 0 |
| 0.self_attn.o_proj | 2048 x 4096 -> 4096 | 107 (8,388,608) | 90 | 151,206 | 33 | 0 |
| 0.mlp.down_proj | 2048 x 14336 -> 4096 | 7 (29,360,128) | 6 | 11,826 | 46 | 0 |
| 15.self_attn.q_proj | 2048 x 4096 -> 4096 | 36 (8,388,608) | 32 | 48,416 | 38 | 0 |
| 15.self_attn.o_proj | 2048 x 4096 -> 4096 | 307 (8,388,608) | 182 | 310,669 | 43 | 0 |
| 15.mlp.down_proj | 2048 x 14336 -> 4096 | 42 (29,360,128) | 40 | 61,683 | 36 | 0 |
| 31.self_attn.q_proj | 2048 x 4096 -> 4096 | 65 (8,388,608) | 64 | 69,508 | 39 | 0 |
| 31.self_attn.o_proj | 2048 x 4096 -> 4096 | 81 (8,388,608) | 71 | 112,324 | 28 | 0 |
| 31.mlp.down_proj | 2048 x 14336 -> 4096 | 68 (29,360,128) | 58 | 78,739 | 43 | 0 |

(out of 8,388,608 outputs per layer.) Activation scales are equal everywhere; a differing
code is off by one; vLLM's activation codes never use -128 (its rule saturates at 127 in
magnitude). vLLM's rule written in torch (`round(x * fl32(127/absmax))`) gives vLLM's codes
exactly, and with vLLM's epilogue order the output is vLLM's bit for bit on every layer.
So the published runtime's linear layer is reproducible in the injector with two
one-line changes; most of the injector's output differences come from the few differing
codes (one code changes a whole token's output row), the rest from the epilogue order.
(The "injector" columns are the law `div`.)

With the two changes in the code (law `vllm`, 2026-11-24, `FixedPointLinear` on the
stored codes, CPU): on all nine layers 0 activation codes, 0 scales and **0 outputs**
differ from vLLM's; the same code with law `div` gives again exactly the differing-code
and differing-output counts of the table (46 / 23,388 ... 68 / 78,739), so the old law is
reproduced too.

**Whole model, teacher-forced.** The scaled-page study's protocol (LongBench
2WikiMQA through the out-of-tree `lbtf_2wikimqa` task, chat template, `--max-length 32768`,
batch 1, ll scored in float32), the first 50 examples (doc 0..49, 1,233 to 16,269 tokens,
mean 7,139), the study's dense reference attention spec (`ref_bf16`:
`scaled_page_attention` with `exact: true`, dense prefill on SDPA) in every injector row.
vLLM scored the same token ids (logged from the injector's lm-eval requests; identical in
every injector run) with `prompt_logprobs`; its attention is its own (FlashAttention).

| row | mean ll | greedy | mean dll vs bf16 | mean abs dll vs bf16 | mean abs dll vs W8A8 on vLLM | greedy same as bf16 |
|---|---|---|---|---|---|---|
| bf16, injector | -4.1125 | 0.36 | +0.0000 | 0.0000 | 0.5598 | 50/50 |
| bf16, vLLM 0.8.4 | -4.1278 | 0.34 | -0.0154 | 0.0734 | 0.5724 | 49/50 |
| W8A8 checkpoint, vLLM 0.8.4 (reference runtime) | -4.0505 | 0.32 | +0.0620 | 0.5598 | 0 | 48/50 |
| W8A8 checkpoint, injector, stored codes, law `div` (the default until 2026-11-24) | -4.0435 | 0.26 | +0.0690 | 0.5950 | 0.3766 | 45/50 |
| the same with vLLM's activation rule and epilogue (experiment, a patch outside the code) | -4.1344 | 0.28 | -0.0219 | 0.6168 | 0.3542 | 44/50 |
| W8A8 checkpoint, injector, stored codes, law `vllm` (the default since 2026-11-24) | -4.1344 | 0.28 | -0.0219 | 0.6168 | 0.3542 | 44/50 |
| bf16 re-quantized by the injector (int8row, absmax/127; law `div`: measured before the default changed) | -4.1301 | 0.30 | -0.0176 | 0.4260 | 0.4606 | 45/50 |
| scaled-page policy f016_u4lv, bf16 linears (the engine study's policy run) | -4.4219 | 0.34 | -0.3094 | 0.8896 | 1.1186 | 45/50 |

The `vllm` row (2026-11-24, RTX A6000, 168 s) gives the
experiment's log-likelihood exactly on all 50 examples: the law in the code is the law the
experiment patched in, and the entry quantization it adds (codes handed to the policy and
quantized again) changes no code. Model-level numbers still differ from vLLM's own run by
0.35 per example (attention, norms, the rest of the model are not vLLM's); the per-layer
check above is the bit-exactness evidence.

What it says:

- **No mean loss from W8A8 is visible on 50 examples**: the four W8A8 rows' means sit
  within 0.09 nats of bf16 on both sides; the attention policy's -0.31 is the larger
  effect. Greedy (whether the answer is the argmax) drops from 0.36 to 0.26..0.32, which
  is 2 to 5 examples of 50.
- **Per example, quantized activations are chaotic**: changing one-LSB rounding
  boundaries (about 1e-5 of the activation codes) and the epilogue's fp32 association moves
  an example's ll by 0.33 nats on average (stored-codes row against the experiment row),
  as much as the injector differs from vLLM (0.35..0.38). In bf16 the two runtimes differ by
  0.073. A model-level ll comparison therefore cannot show bit-exactness of a W8A8
  datapath; the per-layer check above can, and does.
- **Stored codes against re-quantization**: re-deriving the codes from the bf16 weights
  (the injector's int8row path before this loader) is a different model (0.46 mean abs
  against the checkpoint on vLLM), not the published one.
- The bf16 row on this A6000 differs from the same spec's earlier run on an L40 (the
  study's `tiers2` `ref_bf16`, older injector commit) by 0.083 mean abs per example: bf16
  kernels differ between GPUs too.

## 4. What remains float in a whole decode step

With the linear layers on the checkpoint's integers and attention on the engine
(`op_spa`, integer online softmax, `acc`/`den` out), this is what a decode step of
Llama-3.1-8B still computes in float. "Pinned fp32" means the golden model defines every
operation's order (reductions included: torch's GPU reductions are not a pinned order, so
the golden would need its own sequential or fixed-tree reduction) and the hardware
follows it; "integer law" means an integer definition published by someone else (the one
nearest at hand is the fable5_llm project's `ref/quant_spec.md` / `ref/layer_fixed.py`,
MIT: `fx_rsqrt`, `fx_recip`, `fx_silu`).

| step (per layer unless noted) | float today | options | a hardware unit would need |
|---|---|---|---|
| embedding (once per token) | bf16 table row | keep (a gather, no arithmetic) | a read of 8 KB per token |
| RMSNorm x2 (+ final norm) | fp32 sum of squares over 4096, mean + eps, rsqrt, multiply, cast to bf16, multiply by the bf16 weight (Hugging Face order) | pinned fp32; or an integer law (fx_rsqrt) | a 4096-term fp32 (or integer) reduction, one rsqrt per token (table + Newton step), 2 x 4096 multiplies |
| activation quantization (4 distinct inputs: q/k/v share one, gate/up share one) | absmax over the vector, `absmax/127`, `127/absmax`, a multiply and round-saturate per element | the checkpoint's runtime law (vLLM, section 2): no choice to make | a max reduction, one fp32 divide and one reciprocal per vector, a multiplier and rounder per lane |
| linear epilogue (7) | int32 -> fp32, x s_w, x s_x, round to bf16 | vLLM's order (section 2) | an int-to-float converter and two fp32 multipliers per output lane |
| rotary embedding on q and k | cos/sin from `inv_freq` (llama3 scaling) in fp32, cast to bf16, `q cos + rot(q) sin` in bf16 | pinned: a precomputed bf16 table per position plus a bf16 multiply-add; or an integer rotation (would be our invention) | a table (128 values x position) and a multiply-add per element |
| query quantization and KV write into the engine's format | the engine study's scales (keys static per channel folded into the int8 query; per-token value scale `u16`) | the engine study's golden already defines them (`spa_frame`, `write_kv_image`); keep | a scale multiply and round per element, a per-token max |
| attention normalisation and output | `acc / den` and the value scale, to bf16 | pinned fp32 divide; or an integer law (fx_recip) | one reciprocal per query head, a multiply per output element |
| residual adds x2 | bf16 + bf16 | keep: one add and one rounding to bf16 per element, no order to pin | a bf16 adder per lane |
| SiLU(gate) x up | bf16 SiLU (fp32 inside torch) then bf16 multiply | pinned fp32 (exp and reciprocal); or an integer law (fx_silu) | an exp or sigmoid unit (table or polynomial) and a multiplier per lane |
| `lm_head` (once per token) | bf16 GEMV 128256 x 4096 (ignored by the checkpoint), fp32 accumulate in some order | keep bf16 with a pinned accumulation order; quantizing it would be our invention | a bf16 MAC array with fp32 accumulators, 1.05 GB of weights read per token |
| sampling (once per token) | argmax (greedy) or softmax sampling | argmax needs only comparisons; ll scoring stays on the host | a max-index reduction over 128,256 values |

## Code

- `torch_model_injector/compressed_checkpoint.py`: `read_scheme`, `inventory`,
  `inventory_markdown`, `load_model(path, float_weights=...)`, `StoredWeight`.
- `fixed_point.FixedPointLinear` takes a linear's `tmi_stored_weight` instead of
  quantizing (refused unless the shared spec says int8 symmetric `per_row_absmax` for
  input and weight; a non-exact cell is refused when the codes use -128, outside the
  twin's table). `describe()` reports `weight_source`.
- `eval.Evaluator` loads a compressed-tensors checkpoint through the loader; the result
  records `_run_meta.compressed_checkpoint`, the record variant ends in `+stored-codes`
  and its note names the checkpoint.
- Tests: `tests/test_compressed_checkpoint.py` (a tiny synthetic checkpoint in the same
  format: codes with -128 and GPTQ-like moves, two shards).
