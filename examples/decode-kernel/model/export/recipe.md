# The published recipe: Meta's Llama-3.2-1B SpinQuant INT4 export

What Meta's on-device quantised 1B model (`meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8`)
computes, read from Meta's public material, and every place where the decode kernel's
contract (`decode-kernel/contract.md` at its commit `09010c7`) or its emulator
(`model/dk_emu.py` at the same commit, vendored here under `model/kernel/`) disagrees.
Written 2026-11-27; revised the same day after a review (items W1, W2,
U1-U4) and the project lead's answer on the attention scales: revisions are marked
*(rev. 2)*. The kernel study has since taken D1 and D3 (its commit `da113ec`, "A2"),
and this study is re-pinned at `ba7f0fa` (A2's dossier; the pinned files are byte-equal to `da113ec`'s). The kernel's raw-page value bytes are now two's complement; this study packs no K/V image, so nothing here depends on it.

**Why this file matters.** The kernel's hardware is only ever compared with our emulator,
so a misread recipe passes every hardware check. Section 4 is the safeguard. Each
statement carries its source and a status: **confirmed (source)** is read in Meta's code
or documentation; **confirmed (data)** is read in the published file itself, or measured
by this study's export or accuracy run (`export.md`); **inferred** is my reading, with
the reason. These numbers are study outputs and not framework records (a framework limitation noted by the study
F2).

## 1. Sources

Source code was fetched as raw files from the public repositories at the named tags on
2026-11-27. Local copies are under `<data>/web/`; they are not
committed, because the repositories carry their own licences.

| Id | What | Where |
|---|---|---|
| MC | Model card of the export, "Quantization" section (lines 285-301) | `README.md` of the HF snapshot `b8c08c95d0476ccb6fc86e9410818d602ecca19d` (local HF cache); the same text is in ExecuTorch's README (ET-R, lines 40-56) |
| PJ | `params.json` of the export (`quantization_args.group_size = 32`, `use_scaled_rope = true`, `rope_theta = 500000`, `norm_eps = 1e-5`) | same snapshot |
| CK | The published file `consolidated.00.pth` (sha256 `c14adb6b...ef2a5`, 261 tensors) | same snapshot; inspected by `model/dk_export.py` |
| ET-R | ExecuTorch `examples/models/llama/README.md`: the SpinQuant export command (lines 186-208: `--preq_mode 8da4w_output_8da8w --preq_group_size 32 --preq_embedding_quantize 8,0 --use_spin_quant native -d fp32 -kv --use_sdpa_with_kv_cache`, no `--quantize_kv_cache`) | github.com/pytorch/executorch, tag `v0.5.0` |
| ET-PQ | `.../source_transformation/pre_quantization.py`: block linears to torchao `Int8DynActInt4WeightLinear` with zero points set to zero; `output` to `Int8DynActInt8WeightLinear`; embedding to `QuantizedGroupEmbedding` (8-bit, group size 0 = per row) | same tag |
| ET-SQ | `.../source_transformation/spin_quant.py`: `inject_fast_hadamard_transform_native_for_spin_quant` wraps `FeedForward` as `w2(fast_hadamard_transform(silu(w1 x) * w3 x))`; docstring: "SpinQuant needs two Hadamard matrixes: R3 and R4. Here we are only injecting R4 in the feed forward layer. R3 needs to be injected as well when KV cache quantization is enabled." | same tag |
| ET-Q | `.../source_transformation/quantize.py`: `linear_forward_8da8w` (lines 443-469: `per_token_dynamic_quant`, then `dequantize_per_channel`, then `F.linear`); `QuantizedGroupEmbedding` registers `scales` as float16 (lines 715-726) | same tag |
| ET-H | `extension/llm/custom_ops/spinquant/fast_hadamard_transform.h` and `op_fast_hadamard_transform.cpp`: power-of-two (or 28 x power-of-two) size; natural-order butterfly (`fast_hadamard_transform_unnormalized_simple_impl`, FFHT on x86/Arm for float), then `normalize_after_fht` multiplies by `1 / (2^(k/2) * (k odd ? sqrt 2 : 1))`, `k = log2 n` | same tag |
| ET-M | `.../rope.py` (`apply_scaling` with low 1, high 4, old context 8192; `precompute_freqs_cis`; `apply_rotary_emb` on pairs `(2i, 2i+1)`), `model.py` lines 149-155 (`rope_scale_factor = 32` for models other than llama3 and llama3_1), `llama_transformer.py` (`RMSNorm`: `x * rsqrt(mean(x^2) + eps) * w` in float32; `FeedForward`) | same tag |
| AO | torchao `quantization/GPTQ.py` `linear_forward_8da4w` (lines 928-969: `per_token_dynamic_quant(x)`, then `dequantize_per_channel_group(w, scales, zeros, -8, 7, int8, groupsize)`, then `F.linear`); `quantization/utils.py` `per_token_dynamic_quant` (lines 545-574: `choose_qparams_per_token_asymmetric(x, int8)`, `quantize_per_token(..., -128, 127)`, `dequantize_per_token`) | github.com/pytorch/ao, tag `v0.7.0` |
| PT | PyTorch `torch/ao/quantization/fx/_decomposed.py`: `_choose_qparams_per_token_asymmetric_impl` (lines 790-830), `quantize_per_token` (882-917), `dequantize_per_token` (940-969), `dequantize_per_channel_group` (1082-1125) | github.com/pytorch/pytorch, tag `v2.5.0`; also the installed torch 2.14 (see 3.3) |
| SQ | SpinQuant: `README.md` "3. Export to ExecuTorch"; `scripts/32_eval_ptq_executorch.sh` (`--w_bits 4 --a_bits 8 --w_clip --w_groupsize 32 --a_asym --rotate --export_to_et`); `eval_utils/main.py` (online full Hadamard on every `down_proj` input; embedding and `lm_head` 8-bit per channel by round to nearest when exporting for ExecuTorch); `eval_utils/rotation_utils.py`; `utils/fuse_norm_utils.py`; `utils/convert_to_executorch.py`; `utils/quant_utils.py`; `ptq.py` (unties the head) | github.com/facebookresearch/SpinQuant, branch `main` as read on 2026-11-27 (no tag; whether `main` equals the code Meta exported with in October 2024 is not known) |

Not read: the SpinQuant paper (arXiv 2405.16406); XNNPACK's kernels, which run the `.pte`
on the phones where Meta measured its figures (section 3.4).

## 2. The recipe, item by item

### 2.1 Which layers, at which precision

| Item | Recipe | Status, source |
|---|---|---|
| Block linears (`wq wk wv wo w1 w2 w3`, all 16 layers) | 4-bit weights, one scale per group of 32 inputs of an output row; 8-bit dynamic per-token activations | confirmed (source) MC, ET-R, ET-PQ, AO; confirmed (data) CK: codes int8 in [-8, 7], scales float32 `[rows, d_in / 32]` |
| Classification layer (`output`, the LM head) | 8-bit weights, one scale per output row ("per-channel"); 8-bit dynamic per-token activations | confirmed (source) MC, ET-PQ, ET-Q; confirmed (data) CK: codes int8 in [-128, 127], scales float32 `[128256, 1]` |
| Embedding (`tok_embeddings`) | 8-bit weights, one scale per row (token); weight-only, no activation quantiser | confirmed (source) MC, ET-R (`--preq_embedding_quantize 8,0`), ET-PQ; confirmed (data) CK: int8 in [-128, 127], scales `[128256, 1]` |
| Head and embedding tied? | No: separate tensors, separately quantised (SpinQuant unties the head before rotating, `ptq.py`) | confirmed (source) SQ; confirmed (data): codes and scales differ |
| RMSNorm gains | Folded into the following linears before rotation; the file's gains are all 1.0, final norm included | confirmed (source) SQ `fuse_norm_utils.py`; confirmed (data) |
| Attention arithmetic and KV cache | Float32 scaled dot-product attention; float32 KV cache (no `--quantize_kv_cache`; R3 not injected) | confirmed (source) ET-R, ET-SQ, ET-M |
| Everything between linears | Float32 (`-d fp32`) | confirmed (source) ET-R |

### 2.2 Weights: grouping, zero point, storage

- **Grouping axis and size.** Groups run along the input axis of each output row: 32
  consecutive inputs of one row share one scale. Shape of `.scales` is `[out, in / 32]`
  (64 groups for `d_in = 2048`, 256 for the down projection's 8,192). Confirmed (source)
  PT `dequantize_per_channel_group` (reshape of `w` to `(-1, group_size)` row-major), SQ
  `convert_to_executorch.py` (`scale[:, ::group_size]`); confirmed (data) CK.
- **Zero point.** None: weights are symmetric. ExecuTorch sets the linear's zero points to
  zero (`new_linear.zeros = torch.zeros_like(...)`, ET-PQ); the file has no zero tensors
  (CK). Code range `[-8, 7]` (SpinQuant's symmetric quantiser clamps to `[-(maxq+1), maxq]`,
  `maxq = 7`, SQ `quant_utils.py`; the file's codes reach both ends, CK). Dequantised
  weight `w = code * scale`.
- **How the codes were chosen.** GPTQ with a clipping search (`--w_clip`) for the block
  linears; round to nearest, 8-bit per channel, for the embedding and the head. Confirmed
  (source) MC ("SpinQuant ... together with GPTQ"), SQ. This does not affect the kernel,
  which reads the codes as published.
- **Storage.** `layers.<l>.attention.{wq,wk,wv,wo}.weight` and
  `layers.<l>.feed_forward.{w1,w2,w3}.weight`: int8 tensors holding one int4 code per
  byte, unpacked, `[out, in]`; `<name>.scales`: float32 `[out, in / 32]`;
  `tok_embeddings.weight`, `output.weight`: int8 `[128256, 2048]`;
  `tok_embeddings.scales`, `output.scales`: float32 `[128256, 1]`; norms bfloat16. `w1`
  is the gate, `w3` the up projection, `w2` the down projection (ET-M `FeedForward`).
  Confirmed (data) CK, (source) SQ `convert_to_executorch.py`.
- **q and k row order.** Meta's native layout: rotary pairs are adjacent channels
  `(2i, 2i+1)` of each head. SpinQuant converts from the HF layout with `un_permute` on q
  and k (weights and scales) before saving. Confirmed (source) SQ
  `convert_to_executorch.py`, ET-M `apply_rotary_emb`. *(rev. 2, U1: the earlier
  "confirmed (data)" by the emulator's agreement with the reference was circular, since
  the reference applies interleaved rope to unpermuted rows and the emulator rotate-half
  rope to permuted rows, the same function either way.)* Confirmed (data) independently by
  `model/check_qk_layout.py` (output `<data>/dk-export/eval/qk_layout.json`;
  the review made the same check, a review). R1 and the gain fold leave row norms
  unchanged, so each published dequantised q/k row's norm must equal the HF float row's
  norm times the gain, and it does. Under SpinQuant's `un_permute` the mean relative
  difference is 0.15-0.22 % at layers 0, 7 and 15 for `wq` and `wk`; under the identity it
  is 29-54 %.

### 2.3 Where the rotations are merged

SpinQuant (SQ `eval_utils/rotation_utils.py`, `eval_utils/main.py`), all confirmed (source):

- the RMSNorm gains are first folded into the next linears, and the embedding rows are
  centred (`fuse_layer_norms`);
- **R1** (2048 x 2048 orthogonal, learned): the embedding and the head are multiplied by
  R1 on the right; `wq wk wv w1 w3` on their input side; `wo w2` by `R1^T` on their output
  side. The rotation is merged, with no run-time cost;
- **R2** (64 x 64 per layer, learned): merged into the output side of `wv` and the input
  side of `wo`, per head. Merged, no run-time cost;
- **R4** (an exact 8192-point Hadamard): merged into the input side of `w2`, **and
  applied online to the down projection's input activations at run time**
  (`online_full_had = True` for every `down_proj`; ExecuTorch's
  `fast_hadamard_transform` before `w2`, ET-SQ). This one is not free: the kernel must
  compute it (D1);
- **R3** (the online Hadamard on queries and keys): not used, because the KV cache is not
  quantised (ET-SQ docstring).

### 2.4 Activation quantiser: placement and range rule

- **Placement.** Before every block linear and the head, on the linear's input vector
  (torchao fake quantisation inside `Int8DynActInt4WeightLinear` and
  `Int8DynActInt8WeightLinear`): the normed attention input (shared by q, k and v, which
  get identical codes), the attention output (before `wo`), the normed MLP input (shared
  by `w1` and `w3`), the **Hadamard-transformed** SwiGLU output (before `w2`), and the final
  normed state (before the head). Five sites a layer plus the head, as the kernel has.
  Confirmed (source) AO, ET-Q, ET-SQ.
- **Range rule** (PT `_choose_qparams_per_token_asymmetric_impl`, "based on XNNPACK"):
  per token (the whole vector), `lo = min(min x, 0)`, `hi = max(max x, 0)`;
  `scale = (hi - lo) / 255`, clamped below at `eps = 2^-23` (float32 epsilon); the zero
  point is taken from whichever end has the smaller error:
  `zp = (qmin + lo/scale) + (qmax + hi/scale) > 0 ? qmin - lo/scale : qmax - hi/scale`,
  clamped to `[-128, 127]`, then rounded (`torch.round`, half to even). Confirmed (source)
  PT.
- **Codes.** `q = clamp(round(x * (1 / scale) + zp), -128, 127)`: the zero point is added
  **before** rounding (PT `quantize_per_token`). Dequantised `(q - zp) * scale`.
- **Linear.** `F.linear(x_dq, w_dq)` in float32: a float matrix product of the
  dequantised activation and weights (AO, ET-Q). The integer form the kernel uses
  (`sum (code - z) * w`, then one scale) is the same quantity up to float rounding.
  Confirmed (source).

### 2.5 The online Hadamard (R4)

`w2`'s input `a = silu(w1 x) * w3 x` (8,192 values) is replaced by `H a / sqrt(8192)`,
with `H` the 8192 x 8192 Sylvester (natural-order) Walsh-Hadamard matrix, before the
activation quantiser of `w2`. ExecuTorch computes it as 13 butterfly stages, then
multiplies by `1 / (2^6 * sqrt 2)`. Confirmed (source) ET-SQ, ET-H, SQ `main.py`;
confirmed (data): without it, Meta's reference gives perplexity 373,741 on the first
sample window (with it 10.35), and the kernel's emulator 322,756 (`export.md` 3).
FFHT's internal order is not read here; the transform is the same matrix (inferred from
ET-H, which calls FFHT and the simple loop interchangeably by platform). The review read
FFHT's aarch64 path (strides increasing, plain add and subtract) and found it suggests
bit-equality with the simple loop, unrun (a review, "Verified").

### 2.6 Rotary embedding

Llama 3 frequency scaling: `f_i = theta^(-2i/64)`, `theta = 500000`, then
`apply_scaling` with scale factor 32, low-frequency factor 1, high-frequency factor 4,
original context 8192 (wavelength below 2048 kept, above 8192 divided by 32, smooth
between). Pairs `(2i, 2i+1)` in Meta's layout. Confirmed (source) ET-M, PJ; the HF float
checkpoint's `config.json` gives the same four numbers.

### 2.7 Other constants

`norm_eps = 1e-5`, 16 layers, `d = 2048`, 32 query heads over 8 KV heads of 64, MLP 8,192,
vocabulary 128,256 (PJ; confirmed (data) CK shapes). BOS 128000 (ET-R's export metadata
`get_bos_id: 128000`; *(rev. 2, U4: PJ, cited before, has no BOS)*).

## 3. Meta's reference arithmetic, as this study rebuilt it

### 3.1 What ran

`model/meta_ref.py` is a transcription of ExecuTorch's eager model (ET-M, ET-PQ, ET-Q,
ET-SQ) on the published file. It calls PyTorch's own `quantized_decomposed` ops for every
quantise and dequantise step. ExecuTorch and torchao are not installed on any host this
study may use, and installs are not allowed, so the torchao and ExecuTorch wrappers
around those ops (a few lines each, AO and ET-Q) are transcribed.

### 3.2 Rounding of scales and tables in Meta's arithmetic *(rev. 2, W1: corrected)*

The first version said the embedding scale is float16 and everything else float32. That
was wrong. The review traced ExecuTorch's load path at v0.5.0 (a review):

1. **Load.** The checkpoint is loaded with `load_state_dict(..., assign=True)`
   (`model.py:235-239`). The file's float32 scales therefore replace the modules'
   buffers; `QuantizedGroupEmbedding`'s float16 buffer is never used.
2. **Cast to bf16.** `get_eager_model` casts the whole model to the checkpoint's dtype
   (`model.py:261-264`). That dtype is taken from the file's first tensor
   (`checkpoint.py`), which is bfloat16 in the published file. So every group scale, the
   head and embedding scales and the rotary `cos`/`sin` tables are rounded to bfloat16.
3. **Cast back.** `-d fp32` then casts the model back to float32 (`export_llama_lib.py:929-936`).
4. **On the phone.** The XNNPACK delegate converts the block linears' group scales to
   bfloat16 again, by multiplying by `1.00389105f` and truncating
   (`XNNCompiler.cpp:63-76`, `:405-418`), not by rounding to nearest.

Status: confirmed (source) by the review for steps 1 to 4; I did not read those files
myself. The review also confirmed (data) that the published scales are true float32:
13,941 of 8.4 M `w1` scales are bf16-exact, none of the head's or embedding's.

`model/meta_ref.py` now applies step 2 (`rounding="bf16"`, the default). Measured on the
same GPU and sample (`export.md` 3):

- the reference moves from 13.186 to 13.202 perplexity (+0.12 %);
- 97.5 % of next tokens agree between the two versions. This is about the reference's
  own run-to-run noise: the review found the same `meta_ref.py` agrees with itself
  across GPU and CPU at 98.1-98.3 %, with perplexity 0.03-0.15 % apart.

**Consequence.** The kernel's 16-bit group mantissas (at least 11.7 significant bits,
export.md 2.2) are finer than Meta's deployed bfloat16 scales (8 significant bits,
truncated on the phone). The kernel's scale format is not the reason for any difference
from Meta's model.

The Hadamard transform in `meta_ref.py` uses the simple butterfly (2.5).

### 3.3 Torch version

The installed torch (2.14) returns the activation scale as float64, so the activation
rounding runs in float64. PyTorch 2.5.0 (PT), current when Meta exported, returns
float32. This changes the last bits of the activation codes, nothing more (inferred).

### 3.4 Not reproduced: the phone's runtime

The `.pte` that phones run executes XNNPACK kernels. Meta's published accuracy figures
were measured with those kernels on the phone. Two differences from the eager definition
are known from source (a review):

- the bf16 truncation of the block scales (3.2, step 4);
- XNNPACK's own per-token quantiser (`src/xnnpack/quantization.h`): scale
  `1 / (255 / range)`, and a zero range gives scale 1, not an eps clamp.

The reference here is the eager definition, not those kernels.

## 4. Disagreements with the kernel's contract and emulator (`09010c7`)

"Contract" is `decode-kernel/contract.md`, "emulator" `model/dk_emu.py`, both at
`09010c7`. Each item is marked **must change** (the kernel computes something else than
the published model), **text** (a statement in the contract or a project note is wrong, the
arithmetic is not), or **note** (a difference in bits that is the emulator's own
definition and acceptable).

### Confirmed from source (and, where stated, by data)

- **D1. must change (taken by the kernel at `da113ec`, its A2: op `had`, configuration
  `HAD`; this study's `had_f32` equals it bit for bit, `model/test_l1b.py`): online
  Hadamard before the down projection was missing.** The
  published `w2` expects `H a / sqrt(8192)` as its input (2.3, 2.5). The contract computes
  `down_in_quant(swiglu(g, u))` (section 1.1, section 6.1 table, unit list 1.2), and so
  does the emulator (`DkEmulator.layer`).
  - Effect (confirmed (data)): perplexity 322,756 on the first window, top-1 agreement
    with the float model 0.0 %.
  - With the op `had` this study proposes (`model/dk_l1b.py::had_f32`), the full sample
    gives 71.0, and 13.19 with float attention (export.md 3).
  - Needed: a new op in the emulator and contract (the order is declared in
    `dk_l1b.py`: 13 butterfly stages `(a + b, a - b)`, step 1 first, each rounded and
    flushed, then `* f32(1 / (64 f32(sqrt 2)))`); a place in the unit plan (it needs the
    whole 8,192-vector, like `d_quant`'s range pass, so `d_quant`'s MLP instance or a
    `d_had` task between `d_swiglu` and `d_quant`); a probe tap; and a cycle budget.
  - Estimate (D): 13 passes over 8,192 elements at `W_E = 16` is 6,656 cycles a layer
    before the DOWN stream can start, about 106,000 cycles a token, +9.6 % on contract
    3.6's 1,112,388.
  - The final multiply can be dropped if `2^-6.5` is folded into `w2`'s group scales at
    export: the activation quantiser is invariant to a power-of-two scale, but `sqrt 2`
    is not one, so the mantissas would be re-rounded. This is an option, not tested.
- **D2. text, export: rotary pairs.** C6 chooses pairs `(c, c + 32)` "the public
  checkpoint's convention, so the export permutes no q/k rows". That holds for the HF
  float checkpoint, not for the published quantised file, which is in Meta's interleaved
  layout `(2i, 2i+1)` (2.2). The kernel can keep C6: `dk_export.py` permutes the q and k
  rows of every head (row `a * 32 + i` takes Meta's row `2i + a`, with its scales). This
  is exact, because each row carries its own group scales. C6's reason and a project note
  should say that the export permutes.
- **D3. must change (emulator; taken at `da113ec`: `ROPE_SCALE`, `rope_freqs`; the
  export now uses the kernel's table and its tensor digest is unchanged): rotary
  frequency scaling.** `dk_emu.rope_table` at `09010c7` uses
  `theta^(-2i/HD)` without Llama 3 scaling. The published model and the float model use
  factor 32 (2.6). The export writes its own table (`dk_export.rope_table`, float64, rounded
  once, 65,536 positions); the emulator's table function must take the scaling, or the
  export's table must become the definition. Contract 3.4 already says the frequencies
  "including any rope scaling" are read at R2. The effect over 2,048 positions was not
  measured separately.
- **D4. text: the bound on the scale rounding.** Contract 3.1 says the relative change of
  a group scale is at most 2^-16. With one exponent a row, that holds only for the row's
  largest group.
  - Measured on the published scales (confirmed (data), export.md 2): at most 1.45e-4,
    in `wo`, whose rows have a largest-to-smallest group-scale ratio up to 11.2, so the
    smallest group keeps 11.7 mantissa bits. At most 6.3e-5 in the other matrices. A
    per-group exponent would give 1.53e-5 everywhere.
  - The dequantised matrices change by at most 1.45e-5 (Frobenius, relative).
  - Contract 3.1 also says "the smallest `e`", while the emulator uses the largest
    `e` (`scale_format`, "as corrected by PROPOSED P1"). The export follows the emulator.
    3.1 is to be corrected; the arithmetic is not.
- **D5. note: `-128` in the head and the embedding.** 63,218 head codes and 62,218
  embedding codes are -128 (confirmed (data)). The contract's int8 format, the two-pass
  head (`hi = -8`, `lo = 0`) and the width proof (`|w| <= 128`) cover it. The toys' export
  (`quant_row8`) never makes -128, so no toy test exercises it. A test vector should.
- **D6. note: the activation quantiser's rounding is not Meta's bit for bit.** Same range
  rule (`lo`, `hi` with 0, 255 levels), different arithmetic:
  - Meta adds the zero point before rounding, `round(x/s + zp)`; the emulator rounds
    first, `rne(x * inv) + z` (the kernel study's question log, F4 already notes the tie case). They differ at exact
    halves when `zp` is odd, and also just off a half, because in float32 `x/s + zp` is
    itself rounded *(rev. 2, U4)*.
  - Meta takes the zero point from the end with the smaller error (2.4); the emulator uses
    `rne(-lo * inv)`.
  - Meta uses `1 / (rg / 255)`; the emulator uses `255 * recip(rg)`.
  - Meta clamps the scale at 2^-23; the emulator gives an all-zero vector `s = 0` and
    codes 0 (C17). Meta then gives `zp` codes, the same values after dequantisation.
  - Meta's int8 `[-128, 127]` with `zp` is the emulator's uint8 `[0, 255]` with `z`,
    offset by 128 (exact).
  - Effect, all differences outside attention together (confirmed (data)): with float32
    attention the emulator gives perplexity 13.190 against the reference's 13.186 (its
    first version) and 13.202 (bf16, 3.2), and 98.1 % / 97.7 % top-1 agreement
    (export.md 3).
  - *(rev. 2, U2)* These are not measured residuals. They are at the reference's own
    run-to-run reproducibility: the same `meta_ref.py` agrees with itself at 98.1-98.3 %
    across GPU and CPU, perplexity 0.03-0.15 % apart (a review).
  - The emulator's definition is acceptable as the kernel's own; the contract should call
    it "not bit-equal to the reference".
- **D7. must change (the kernel's own export rule, not the recipe): the attention scales
  at `l1b`.** *(rev. 2: rewritten after a review and the project lead's answer.)*
  - **What differs from Meta.** Meta's attention and KV cache are float32 (2.1). The
    kernel quantises queries, keys and values to int8: `q_quant`, `k_quant` with a static
    per-channel key scale `s_k`, `v_quant` per token, `sv_quant` against a static base
    `sigma`, then its own integer attention P5 and `attn_norm`. That is the attention
    unit's KIVI-style format (the contract of an earlier attention study of this project, section 3, Phase 1
    formats), and the project lead expects int8 to be sufficient.
  - **What was wrong.** The run used the kernel contract's P6 rules for `s_k`
    (`4 * max(n_c, n_{c +- 32}) / 127` from the k rows' weight norms) and this study's E2
    for `sigma`. P6 is labelled "toy only ... at `l1b` the export (R2) replaces them". It
    was never meant for the 1B model. Under P6, 18.8 % of key codes clip at +-127.
  - **Isolation** (confirmed (data), export.md 3.2; the review's CPU split, a review,
    reproduced on the GPU sample): kernel P5 70.87; the same codes dequantised with a
    float32 softmax 71.41; the same with keys rounded but not clipped 13.206; float32
    attention 13.190. So clipping the keys accounts for the whole gap. P5's integer
    softmax and the q, v and `sv` formats add nothing measurable.
  - **Fixed by the attention unit's own calibration, in the kernel's existing formats**
    (E6, K8-KIVI):
    - `s_k[l, j, c] = absmax_t |k_t[l, j, c]| / 127`;
    - `sigma[l, j] = max_t s_v[t, l, j] / 65535`;
    - calibrated on held-out text (wikitext-2 train, 16,384 tokens).
  - **Result:** perplexity 13.200 (float-attention figure 13.190; reference 13.202);
    next-token agreement 89.3 % with float and 97.2 % with the bf16 reference, the
    reference's own reproducibility. On the scored sample, 0.0095 % of key codes clip, no
    value code clips, and 0.0094 % of `sv` clamp high.
  - **Stand-in comparison.** Calibrating on each scored window itself (the earlier
    study's stand-in) gives 13.201.
  - **The kernel's formats are exactly the earlier study's quantities**: one binary32 `s_k`
    per (layer, KV head, channel) in `kvtab`, folded into the query by `q_quant`; one
    binary32 `sigma` per (layer, KV head); `sv = clamp(rne(s_v / sigma), 1, 65535)`;
    `kappa = s_q log2(e) / sqrt(64)`; `o = acc / den * sigma`.
  - **What differs from the earlier study, none of it of consequence:** the kernel
    multiplies by stored reciprocals (`inv_s_k`, `inv_sigma`, `recip(den)`) and by the
    rounded constant `f32(1/127)` where the earlier study divides. That changes last bits
    only. Keys are quantised after rope in both (the kernel's `k_quant` follows `rope`;
    the earlier study's keys are the cache's).
  - The proposed replacement text for the kernel contract's P6 at `l1b` is in `export.md`
    section 4.
- **D8. text: head and embedding share no codes.** a project note reads the embedding row
  "from the same image when the two tensors share codes". They do not (2.1), so C29's
  separate table is required, not a choice.
- **D9. note: the norm gains are all 1.0.** The kernel's gain images and the multiply by
  `g` remain, harmless (an exact `* 1.0`). Nothing to change.
- **D10. note: the scale precision** *(rev. 2, W1: corrected)*. Meta's arithmetic holds
  every scale (block groups, head, embedding) and the rotary tables in bfloat16, not
  float16 or float32 (3.2). The kernel's 16-bit mantissas are finer than Meta's deployed
  scales. Nothing to change.
- **D11. note: the emulator's own approximations.** The table sigmoid (P3: piecewise
  linear in steps of 1/32, about 1e-5 absolute), the correctly rounded `rsqrt` and
  `recip`, and P5's exponent table are the kernel's own functions, not Meta's. Their
  effect is inside the measured aggregate (13.190 with float attention).

### Confirmed agreements (checked, no change)

- Group size 32 along the row (PJ, CK), with `GROUP = 32` and `m[r, g]` covering columns
  `32g .. 32g + 31` of row `r`.
- Symmetric int4 codes `[-8, 7]` and no zero points; `w = code * scale`.
- One float scale per row for the head and the embedding, 8-bit codes, `16 hi + lo`
  exact (C2).
- 8-bit asymmetric per-token activations at five sites a layer plus the head (C18's 4-bit
  mode `A4` is beyond the recipe: the published model has no 4-bit activations).
- `RMS_EPS = 1e-5`, `ROPE_THETA = 500000`, the shapes of `l1b`.
- The weight bytes the contract budgets (section 3.6): the packed images are exactly
  34,492,928 bytes a port (export.md 2).

### Inferred (not confirmed)

- **I1.** That SpinQuant `main` as read equals the code Meta exported with. Every item
  above that the file itself confirms (layout, ranges, gains, untied head, the
  Hadamard's necessity) does not depend on this; the reading of GPTQ and the clipping
  search does.
- **I2.** That XNNPACK's kernels on the phone compute what the eager definition
  computes. Known from source that they do not, bit for bit: the bf16 truncation of the
  block scales and XNNPACK's own per-token quantiser (3.4). The size of the difference is
  not measured. *(rev. 2)*
- **I3.** FFHT's summation order (2.5). *(rev. 2: the float16 embedding scale is
  withdrawn, 3.2.)*
- **I4.** *(rev. 2, U3(a))* Which ExecuTorch build Meta exported with. The cited v0.5.0
  post-dates Meta's release of 24 October 2024. v0.4.0 has no `pre_quantization.py`, and
  its `spin_quant.py` reads another checkpoint format (`.scale` keys). This is the I1
  question for ExecuTorch.
- **I5.** *(rev. 2, U3(b))* SpinQuant's own simulated arithmetic, under which GPTQ and
  the rotations were calibrated, is not the executor's. It quantises `o_proj`'s input per
  head in groups of 64 and leaves the head's input unquantised (`eval_utils/main.py:119-123`);
  ExecuTorch quantises both per token. "SpinQuant's evaluation" and "Meta's eager
  reference" are two definitions; this study follows the executor's.
- **I6.** *(rev. 2, U3(c))* The deployed context. Meta's export sets
  `--max_seq_length 2048` (ET-R), and nothing in Meta's flow speaks for positions beyond
  2,048. The kernel's `MAX_POS` is 65,536, and this study's evaluation stays within
  2,048.
- **I7.** *(rev. 2, U3(d))* The evaluation is in-domain. The rotations and GPTQ were
  calibrated on WikiText-2 (MC: 800 and 128 sequences of 2,048), and the scored sample is
  WikiText-2's test split. The quantised-versus-float gap measured here is therefore an
  in-domain figure.
- **I8.** *(rev. 2, U3(e))* The runtime's per-token scale form: XNNPACK's `1 / (255 /
  range)` and its zero-range rule (3.4) against PyTorch's `range / 255` clamped at eps.

## 5. Choices this study made for the export (not from the recipe)

- **E1.** *(superseded by E6)* `s_k`: the emulator's rule P6 applied to the dequantised k
  rows, in the kernel's rotate-half order. It clips 18.8 % of key codes at `l1b` (D7).
  The first export (`/data/.../export/`) still carries it.
- **E2.** *(superseded by E6)* `sigma[l, j]` (the value-scale base of `sv_quant`): the
  emulator has no `l1b` rule. This study uses a power of two above the Cauchy-Schwarz bound:
  `|v_c| <= ||w_v,c|| ||x||` with `||x|| = sqrt(2048)` after RMSNorm with unit gains,
  times 1.01, over 127 and 65,535. So `sv` cannot clamp high.
  - Result: `log2 sigma` in -21 .. -17; no clamp either way on the sample; median `sv`
    2,292.
- **E3.** The rotary table of 2.6 with 65,536 positions (`MAX_POS` of `l1b`).
- **E4.** The online Hadamard `had` of D1, first as an op of a subclass of the emulator in
  this study. Since the re-pin at `da113ec` the kernel's own `DkEmulator` applies it, and
  the subclass is gone.
- **E5.** *(an interim rule, superseded by E6 on the project lead's answer)* K8-KMAX: `s_k` = the
  per-channel max of `|k|` over 8 test-split windows disjoint from the scored ones, over
  127, with `sigma` left at E2. Perplexity 13.192 under the re-pinned emulator; 0.012 %
  of key codes clipped (export.md 3.3).
- **E6. K8-KIVI, the attention unit's own calibration, the export's rule at `l1b`.**
  - Keys: `s_k[l, j, c]` is the binary32 nearest `absmax_t |k_t[l, j, c]| / 127`, and
    `inv_s_k = recip(s_k)`.
  - Values: `sigma[l, j]` is the binary32 nearest `max_t s_v[t, l, j] / 65535`, and
    `inv_sigma = recip(sigma)`.
  - `k_t` and `s_v[t]` are what the kernel's emulator presents to `k_quant` (after rope)
    and `sv_quant` (`a * f32(1/127)`).
  - They are computed with float32 attention, so the calibration does not depend on the
    scales it sets.
  - Calibration sample: wikitext-2-raw-v1 train split, 8 sequences of BOS + 2,047 tokens
    (`make_tokens.py --split train`), disjoint from the scored test text.
  - Code: `model/run_k8c.py`. Export: `dk_export.py --attn-cal`, output in
    `<data>/dk-export/export_cal/`.
