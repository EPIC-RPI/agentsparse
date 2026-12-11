# Export and accuracy check (2026-11-27)

What `model/dk_export.py` made from Meta's published weights, what it costs in the
kernel's memory, what each rounding step changes, and the one accuracy check. The recipe
and the list of disagreements are in `recipe.md`. The numbers here are this study's
script outputs, kept as JSON beside the runs; they are not framework records, because no
`asp` command records a model-side export or accuracy run (a framework limitation noted by the study).

## 1. Inputs and outputs

| What | Where | Identity |
|---|---|---|
| Published weights (Meta's licence; local use only, never copied into a repository or anywhere else) | `<hf-cache>/models--meta-llama--Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8/snapshots/b8c08c95d0476ccb6fc86e9410818d602ecca19d/consolidated.00.pth`; the same file is in the GPU hosts' project HF cache (same sha256) | sha256 `c14adb6bf48fd9e81fdc14ebad5ef0ea9f98d50ca3419b28f0b788149c4ef2a5` |
| Float reference | `.../models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6` (bf16, computed in float32) | |
| Kernel code used | `model/kernel/` = `decode-kernel` at `afca140` (adds `DkEmulatorUnit`; A3: l1b tensors only with `scale_rule="calibrated"`; otherwise as `da113ec`: `had`, rope scaling, `l1b` tensors; re-pinned from `09010c7`, which run 1 used) (`dk_config`, `dk_fp`, `dk_emu`, `dk_pack`, `dk_kv`, `system_l1b.toml`, `hw/layout/dk.layout.toml`), pinned in `study.toml` `[[depends]]` (`asp depends check`: OK) | |
| Logical tensors (`l1b`, the names of `dk.layout.toml`) | `<data>/dk-export/export/tensors_l1b.npz` (1.84 GB), `tensors.json` (source digest, rules, rounding report, image digests) | content sha256 `7fe8c0ec20c22a35f00d67c029e37c3373c46fd75387ee93db94c618b5b2323a` (`dk_export.tensors_digest`; the GPU host's own export of the same file gave the same digest) |
| Packed images | `<data>/dk-export/export/{w_port0..23,emb,rope,gains,kvtab,sig_rom}.bin` | sha256 each in `tensors.json` |
| Accuracy run 1 | `<data>/dk-export/eval/run1/` (`summary.json`, `per_token.npz`, `fast_w0_dump.npz`, `check_fast.json`, `diag_attn_float.json`) | code at study commits `e1e3974` (run) and `361b112` (diagnostic); kernel pin `09010c7` |
| Run 2 (superseded by run 3: same code before the re-pin) | `.../eval/run2/` | `a49647d` |
| Run 3: bf16 reference, attention isolation, K8-KMAX | `.../eval/run3/` (`summary_k8b.json`, `per_token_k8b.npz`, `s_k_kmax.npy`, `fast_w0_dump_kmax.npz`, `check_fast_kmax.json`, `COMMIT`) | `f10229e`, kernel pin `da113ec` |
| Run 4: the attention unit's calibration, held out and in-window | `.../eval/run4/` (`summary_k8c.json`, `per_token_k8c.npz`, `s_k_kivi_train.npy`, `sigma_kivi_train.npy`, `fast_w0_dump_kivi_train.npz`, `check_fast_kivi_train.json`, `COMMIT`) | `35626fb`, kernel pin `da113ec` |
| Export with the calibrated attention scales (E6), the one for the kernel at `l1b` | `<data>/dk-export/export_cal/` (same layout; only `kvtab.bin` differs from `export/`) | tensors sha256 `de2f56c101a2bcdaccfc44ba4d5bc04c4f0b05404442b1138ed4c627427bbbe1` |

To rebuild: `python model/dk_export.py` (environment `agentsparse`, about 1 minute: 43 s
for the tensors, 9 s to pack); with E6's scales: `python model/dk_export.py --attn-cal
<data>/dk-export/eval/run4 --out <data>/dk-export/export_cal`.
At the new pin the first export's tensors are unchanged (same digest), with the kernel's
own rotary table in place of this study's.

## 2. Images and rounding

### 2.1 Sizes per port and per token

The packer is the kernel's own `dk_pack.pack`, at `P = 24`, 256-bit beats, the row format
of contract 3.3. A token reads every weight port's image once, front to back, so the
bytes of a port's image are its traffic per token.

| Image | Bytes | Per token | Design a project note | Contract 3.6 |
|---|---|---|---|---|
| `w_port[k]`, each of 24 | 34,492,928 (1,077,904 beats) | 34,492,928 | 33,761,728 | 34,492,928 |
| all 24 weight ports | 827,830,272 | 827,830,272 | 810,281,472 | 827,830,272 |
| `emb` (DDR) | 266,772,480 (128,256 rows of 32 + 2,048) | 2,080 (one row) | 2,048 | 2,080 |
| `rope` (DDR) | 16,777,216 (65,536 positions of 64 f32) | 256 | 256 | 256 |
| `gains` (DDR) | 270,336 (33 rows) | 270,336 if every row is read once a token (contract 1.2 `g_rd`) *(D)* | not counted | |
| `kvtab` (DDR) | 81,920 (16 x 8 entries of 640) | the layer's entries at each BUILD *(D)* | not counted | |
| `sig_rom` | 4,100 | kernel ROM | | |

The weight ports match contract 3.6 to the byte. They carry 2.17 % more than a project note's
estimate (row headers and padding rows, as the contract says). The per-port split is the
contract's: per layer qkv 4,736, o 3,182, gu 25,271 and down 12,470 beats; head 347,360
beats. Every port is 12.9 % of its 256 MiB pseudo-channel.

### 2.2 Relative change of each rounding step

The export's only non-exact steps are the float scales becoming `m * 2^-e`. Every other
step (row permutations, interleaving, the head's nibble split, the code copies) is exact.

| Tensor kind | Groups | Max rel. change of a scale | p99 (worst layer) | Mean | Max with a per-group exponent (for comparison) | Smallest mantissa (bits) | Largest/smallest group scale in a row | Matrix change (Frobenius, max over layers) |
|---|---|---|---|---|---|---|---|---|
| qkv | 16 x 196,608 | 5.38e-5 | 2.57e-5 | 9.0e-6 | 1.53e-5 | 12.97 | 4.55 | 1.08e-5 |
| o | 16 x 131,072 | 1.45e-4 | 3.76e-5 | 1.0e-5 | 1.53e-5 | 11.66 | 11.17 | 1.45e-5 |
| gu | 16 x 1,048,576 | 6.34e-5 | 2.75e-5 | 9.2e-6 | 1.53e-5 | 12.73 | 5.20 | 1.15e-5 |
| down | 16 x 524,288 | 5.83e-5 | 3.10e-5 | 1.2e-5 | 1.53e-5 | 12.83 | 5.37 | 1.37e-5 |
| head (per row) | 128,256 | 1.48e-5 | 1.24e-5 | 5.7e-6 | same | 15.00 | 1 | 6.5e-6 |
| embedding (per row) | 128,256 | 1.48e-5 | 1.32e-5 | 6.3e-6 | same | 15.00 | 1 | 7.3e-6 |

How to read the columns:

- **Mantissa rounding:** a per-group exponent would give at most 1.53e-5 (2^-16) in
  every matrix (the "per-group exponent" column).
- **Exponent choice:** the shared row exponent adds the rest. A group whose scale is `r`
  times smaller than its row's largest keeps about `16 - log2 r` bits, so the worst case
  is 1.45e-4 in `wo`.
- **No group scale became 0.**
- **Exponents** (int8): qkv 21..27, o 21..23, gu 19..26, down 22..23, head 24..26,
  embedding 25..27.
- **Effect on the model:** all of these, together with the activation quantiser's
  different rounding, move the perplexity by 0.03 % relative to Meta's reference
  (section 3: 13.190 against 13.186).

### 2.3 Other tensors

- **`gain`:** all 1.0, as published.
- **`s_k`:** rule P6, range 0.0083 .. 0.0552.
- **`sigma`:** rule E2, `2^-21 .. 2^-17` (4, 11, 79, 31 and 3 of the 128 (layer, KV head)
  pairs at -21, -20, -19, -18 and -17).
- **`rope`:** the Llama 3 scaled table.
- **`sig_table`:** the emulator's.

## 3. The accuracy check

**Sample.** wikitext-2-raw-v1, test split, made by the injector's
`approx_check.text_set`: the documents joined by blank lines; 8 sequences, each BOS then
2,047 consecutive tokens of Llama-3.2's tokenizer; sequence `i` starts at token
`2,047 i`. Each sequence is teacher-forced from an empty cache, so **16,376 next tokens
are scored**. Tokens are in `<data>/dk-export/eval/tokens_w2_8x2048.npy`.
This is WikiText-2, Meta's calibration corpus, so the quantised-versus-float gaps are
in-domain figures (recipe.md I7).

**Runs.** Each run used one H100 NVL, with all GPUs idle beforehand (0 MiB,
0 %): run 1 took 43 s, runs 3 and 4 took 110 s and 73 s.

**Noise.** The reference's own run-to-run reproducibility is 98.1-98.3 % top-1, with
perplexity 0.03-0.15 % apart across GPU and CPU (a review). Agreements at about
97-98 % with the reference are therefore agreement within that noise, not measured
residuals.

### 3.1 Float model, Meta's reference, and the kernel emulator

| Arithmetic | Perplexity | Top-1 agrees with float | Top-1 agrees with Meta ref. (bf16) | Run |
|---|---|---|---|---|
| (a) Float model (bf16 weights in float32) | **12.744** | | 89.2 % | 1 |
| (b) Meta's reference, bf16 rounding of scales and rope tables (recipe.md 3.2; the corrected definition) | **13.202** | 89.2 % | | 3 |
| (b') the same, first version (float32 scales, float16 embedding scale) | 13.186 | 89.5 % | 97.5 % | 1 |
| Kernel emulator at `da113ec`, P6 key scales (as first run) | 70.87 | 42.1 % | 42.4 % | 3 |
| Kernel emulator at `da113ec`, **E6 (K8-KIVI): the attention unit's calibration on held-out train text** | **13.200** | 89.3 % | 97.2 % | 4 |
| Kernel emulator at `da113ec`, E6's rule calibrated on each scored window itself (the earlier study's stand-in) | 13.201 | 89.4 % | 97.3 % | 4 |
| Window 0 only: Meta ref. (b') **without** the online Hadamard | 373,741 | | | 1 |
| Window 0 only: the kernel emulator at `09010c7` (no online Hadamard) | 322,756 | 0.0 % | | 1 |

Run 1's kernel figure at `09010c7` (P6, `kappa_fixed` half to even) was 71.04. The
re-pin's `kappa_fixed` (half up) moves it to 70.87.

### 3.2 Attention isolation (a review, reproduced on the GPU sample; run 3, P6 key scales)

| Attention arithmetic | Perplexity | Top-1 vs float | Top-1 vs Meta ref. (bf16) | Key codes clipped |
|---|---|---|---|---|
| Kernel P5 (as run) | 70.87 | 42.1 % | 42.4 % | 18.8 % |
| The kernel's q/k/v/`sv` codes dequantised, float32 softmax (P5 removed) | 71.41 | 41.9 % | 42.2 % | 18.9 % |
| The same, keys rounded at `s_k` but **not clipped** | 13.206 | 89.2 % | 96.6 % | (16.4 % would clip) |
| Float32 attention on unquantised q/k/v | 13.190 | 89.4 % | 97.7 % | not used |

Clipping the keys is the whole gap. P5's integer softmax and the q, v and `sv` formats
cost nothing visible at this sample size. The review found the same split on CPU,
windows 0-1 (54.35 / 54.55 / 13.94 / 13.93).

### 3.3 The key and value scales

| Rule | Calibration text | Perplexity | Key codes clipped on the scored sample | `sv` clamped | Mean \|key code\| | `s_k` against P6 (log2, median; p90) |
|---|---|---|---|---|---|---|
| P6 (toy rule) with E2 `sigma` | none (weight norms) | 70.87 | 18.8 % | 0 | 65.8 | 0 |
| E5 K8-KMAX (keys only), E2 `sigma` | test split, 8 windows disjoint from the scored ones | 13.192 | 0.012 % | 0 | 36.3 | +0.87; +1.46 |
| **E6 K8-KIVI (keys and `sigma`)** | **train split, 16,384 tokens** | **13.200** | **0.0095 %** | **0.0094 % high, 0 low** | 36.0 | +0.88; +1.47 |
| E6 rule, in-window | each scored window | 13.201 | 0.012 % (0 at layer 0) | 0.024 % high | 39.9 | |

Under E6 no value code clips. `log2 sigma` falls between -24.4 and -20.1, about 3.4 bits
below E2's bound rule, so `sv` keeps more resolution.

**Per layer, E6 held out.**
- Key clip fractions are between 3.7e-5 (layer 0) and 1.3e-4 (layer 14).
- `sv` clamp fractions are between 0 (layer 0) and 3.7e-4 (layer 15).
- The full lists are in `summary_k8c.json`.

**Even in-window calibration clips a few keys.** The scales are calibrated with float32
attention (E6), so from layer 1 on the keys of the P5 run differ slightly from the
calibration's.

**What the larger range costs in resolution.** Against P6, E6's key scales are larger for
96 % of the channels:
- by 2^0.88 at the median, and by at most 2^2.31;
- the mean |key code| falls from 65.8 (many of P6's codes sat clipped at 127) to 36.0;
- 5.8 % of key codes are 3 or less in magnitude (3.4 % under P6).

No accuracy cost is visible: 13.200 against 13.190 with float32 attention, both within
the reference's noise. With held-out calibration the result is not off the
float-attention figure, so the stop condition of item 4 does not
apply.

### 3.4 With the attention unit's own arithmetic (`DkEmulatorUnit`, kernel `afca140`; run 5)

This is what a kernel with the real attention unit is bit-equal to. `attend` is the
unit's golden `spa_frame.attend_frame`, in dense mode, on the kernel's tail-only K/V
image: raw pages of 16 tokens, the online base-2 softmax with floor shifts, and the
64-entry exponent table. The fast path's mode `unit` (`dk_fast.attend_unit`) reproduces it.

Everything else is as E6 held out: the same 16,376 scored tokens and the same
calibrated scales (tensors `de2f56c1...`). The run used one idle H100 PCIe (the first GPU
had become contested), 162 s, at study commit `354373e`. Outputs are in
`<data>/dk-export/eval/run5/`.

| Attention | Perplexity | Top-1 vs float | Top-1 vs Meta ref. (bf16) | Top-1 vs P5 (same scales) |
|---|---|---|---|---|
| P5, the dense definition (run 4) | 13.200 | 89.3 % | 97.2 % | |
| **The unit's `attend_frame`** | **13.192** | **89.3 %** | **97.1 %** | **97.6 %** |

- The mean absolute difference in per-token NLL from P5 is 0.046 nats.
- 0.0095 % of key codes clip and 0.0100 % of `sv` clamp high.
- At 1B the unit's rounding moves the model by much less than the reference's own
  run-to-run noise.

### 3.5 The GPU fast path equals the NumPy emulator

`model/check_fast.py` compares a GPU dump of window 0 with the NumPy emulator run on the
CPU. It is the pinned `DkEmulator` with the exported tensors since the re-pin; before
that, this study's subclass.

What is compared, bit for bit:
- the first 48 positions teacher-forced in full: all 17 block inputs, every quantiser's
  codes and zero points at all 16 layers, and all logits (21,301,248 values);
- six late (position, layer) points, (2047, 0), (1536, 4), (1024, 8), (700, 12),
  (2000, 15) and (1900, 15), with the GPU's own K/V history: the block output, the new
  key, value and `sv` codes, and the head's 128,256 logits.

| Dump | Emulator | Result |
|---|---|---|
| run 1, P6 | `09010c7` + the `had` subclass | equal |
| run 3, K8-KMAX | `da113ec` | equal |
| run 4, E6 held out (`--s-k`, `--sigma`) | `da113ec`; again at `97500f4` (calibrated export) | equal |
| run 5, mode `unit`, E6 held out (`--unit`) | `DkEmulatorUnit` at `afca140` (48 steps, 21.3 M values, and the six late points with full histories up to 2,047 tokens) | equal |
| control: run 5's unit dump against P5's `DkEmulator` | `afca140` | differs (first at step 0, layer 1; every late block output), as it must |

A planted one-ulp change in one block input and one late output was caught (exit 1).

## 4. Proposed replacement for the kernel contract's P6 at `l1b`

For the kernel study's builder, to replace the bullets of P6 that concern `s_k` and
`sigma` at `l1b`. The toy bullets may stay as they are, for the toys only.

> **P6 at `l1b` (the attention unit's calibration; `dk-export` recipe.md E6).** The
> static attention scales of `l1b` are calibrated on data, as the attention unit's own
> contract defines them (the contract of an earlier attention study of this project, section 3, Phase 1 formats):
>
> - **keys:** `s_k[l, j, c]` is the binary32 nearest `absmax_t |k_t[l, j, c]| / 127`, one
>   per layer, KV head and channel, and `inv_s_k = recip(s_k)`;
> - **values:** `sigma[l, j]` is the binary32 nearest `max_t s_v[t, l, j] / 65535`, one
>   per layer and KV head, and `inv_sigma = recip(sigma)`.
>
> `k_t` is the key `k_quant` receives (after `rope`) and `s_v[t]` the value scale
> `v_quant` computes (`a * f32(1/127)`), both from the emulator's arithmetic with float32
> attention in place of `attend` and `attn_norm`, over a calibration sample disjoint from
> any scored text: at `l1b` 8 sequences of BOS + 2,047 tokens of wikitext-2-raw-v1's train
> split.
>
> The export writes them into `kvtab` (3.7). Keys can still clip, and `sv` can still
> clamp, on other text: on the scored test sample 0.0095 % of key codes clip and 0.0094 %
> of `sv` clamp high, and the system check sees every such code. The packer still refuses
> a zero or subnormal scale (6.1). Digests of the calibrated tables are in
> `dk-export`'s `tensors.json` (`export_cal`).

The contract's formats need no change: `s_k`, `inv_s_k`, `sigma` and `inv_sigma` are
already these quantities, in these places (recipe.md D7).

## 5. Not done

- No run of Meta's `.pte` on XNNPACK, whose bf16 truncation and own per-token quantiser
  are known from source only (recipe.md 3.4).
- No 4-bit activation mode (`A4` is not in the recipe).
- No K/V image packing for a prompt (`pack_kv` needs a prompt state).
- No tuning of anything; E6 is the attention unit's own rule, applied once.
- None of these numbers is a framework record (a framework limitation noted by the study).
