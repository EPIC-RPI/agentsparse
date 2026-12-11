# The kernel definition

What the kernel computes, the words it exchanges, where its data sits in memory, and what
"bit-exact" is measured against. This page is a condensed reading of the kernel's
interface contract, which was a long working document revised by the agents as the units
were built; that document is not part of this snapshot. Where this page and the
executable definition disagree, the code wins:

| Part of the definition | File |
|---|---|
| every operation, every bit: the NumPy emulator | `model/dk_emu.py` (`DkEmulator`; `DkEmulatorUnit` with the attention unit's own arithmetic) |
| float operations, rounding, the bit-defined `recip`, `rsqrt`, `sigmoid` | `model/dk_fp.py` |
| parameters of each configuration (toys and `l1b`) | `model/dk_config.py` |
| memory images, weight stripes, HBM binding, call scalars | `model/dk_pack.py`, `hw/layout/dk.layout.toml` |
| the task graph, the command schedule, the error path | `model/dk_graph.py` |
| stream word layouts, unit ids, opcodes, status codes | `hw/streams.toml` (generated from `model/dk_streams.py`) |
| K/V appends and the 4 KiB split | `model/dk_kv.py` |

## 1. What one call computes

One kernel call runs `n_steps` decode steps of Llama-3.2-1B at batch 1, starting from a
K/V cache that the host packed from a prompt, and feeds each step's argmax back as the
next step's input on the card. Per step `s` at position `p = pos0 + s`:

```
h = embed(token)                                     # token: tok0 at s = 0, else the last argmax
for each layer l in 0..15:
    x       = act_quant(rmsnorm(h))                  # 8-bit codes into the linear engine
    q, k, v = row_scale(lin(W_qkv[l], x))            # exact integer dot products, then one scale a row
    q, k    = rope(q, p), rope(k, p)
    for each KV head j in 0..7:
        append k_quant(k_j), v_quant(v_j) at position p
        o_j = attn_norm(attend(q_quant(q of the 4 query heads of j), cache[l, j]))
    h = h + row_scale(lin(W_o[l], act_quant(o)))
    x = act_quant(rmsnorm(h))
    g, u = row_scale(lin(W_gu[l], x))
    h = h + row_scale(lin(W_down[l], hadq(swiglu(g, u))))   # fixed-point Hadamard fused with its quantiser
token = argmax(row_scale(lin(W_head, act_quant(rmsnorm(h)))))
```

`lin` is exact integer arithmetic; everything between two `lin`s is binary32 in a declared
order (section 6). The prompt's K/V state is built off the card; there is no prefill path.
The model point `l1b` (`model/dk_config.py`): 16 layers, hidden width 2,048, MLP width
8,192, 32 query heads over 8 KV heads of width 64, vocabulary 128,256, weight groups of 32,
22 weight ports, pages of 16 tokens, positions up to 65,536.

## 2. Number formats

| Quantity | Format | Granularity |
|---|---|---|
| block weight code | int4, `[-8, 7]` | element |
| weight scale | uint16 mantissa per group of 32 inputs, int8 exponent per row (the largest exponent that keeps every mantissa below 2^16) | group, row |
| LM head and embedding weight | int8, stored as `16 hi + lo` (`hi` signed nibble, `lo` unsigned nibble) for the head; one mantissa and exponent per row | element, row |
| activation code | uint8 `[0, 255]` with a binary32 scale and a uint8 zero point per vector (a 4-bit mode exists) | element, vector |
| key code | int8 `[-127, 127]`, one static binary32 scale per layer, KV head and channel, calibrated on data | element |
| value code | int8 `[-127, 127]` (two's complement in raw pages), one scale per token stored as a uint16 `sv` against a static per-head `sigma` | element, token |
| query code | int8 `[-127, 127]`, one scale per frame, passed to the attention unit as a fixed-point `kappa` | element, frame |
| linear accumulator | int48 (the widest row, 8,192 inputs, needs 41 bits; the head 43) | row |
| attention accumulators | int64 | query |
| block state and every float stage | binary32, subnormal results flushed to zero (sign kept) | element |

The widths are proved by `model/test_dk_bounds.py`, which drives each bound at its extreme
row.

## 3. Units and the task graph

The kernel is one TAPA task graph, `dk_top`: one compute unit, tasks joined by FIFO streams
with valid/ready handshakes, no logic in the top. A sequencer task issues 128-bit commands
and waits for 128-bit done tokens; every other task executes its commands in order.

| Unit | Job | Written as |
|---|---|---|
| `dk_seq` | issue each phase's commands, take one done token a command, check it, write progress, counters and status | HLS C++ |
| `w_rd[0..21]` | stream one weight port in 16-beat bursts | HLS memory task |
| linear engine (`l4_*`) | 22 lane groups of 64 four-bit multiply lanes, one per weight stream, each with its own copy of the activation vector; a row collector | RTL |
| `d_norm`, `d_quant` (`d_hadq` at the MLP's down input), `d_rscale`, `d_rope`, `d_swiglu`, `d_state`, `d_embed`, `d_anorm`, `d_argmax` | the element-wise stages, 8 binary32 lanes over 16-float stream words | HLS C++ |
| `d_qkv` | quantise q, k, v; build the K/V append words and the attention frames | HLS C++ |
| `kv_app[0..7]`, `kv_mem[0..7]` | write one token's K/V into its page (split at 4 KiB boundaries); own one K/V port | HLS (memory tasks) |
| attention unit `attn_k` (2 copies) | sparse or dense attention over one frame: one KV head of one layer at one step with its four queries | RTL |
| `attn_rmux[0..1]` | route an attention copy's reads to the K/V port named in the address; refuse a read outside its port's image | HLS |
| `sb_rd`, `sb_rw` and their arbiters | the two small-buffer masters (embedding, gains, `kvtab`, forced tokens; rotary table, status, probe dump) | HLS memory tasks |
| `d_probe` | write per-step records (tokens, block inputs, quantiser codes) at a run-time probe level | HLS |

Under TAPA an RTL task cannot own a memory-mapped argument, so the RTL units reach memory
only through FIFO pairs and HLS memory tasks. The RTL units are exported into the graph by
the AgentSparse framework (`asp export rtl --wrap tapa`).

## 4. The sequence of a step

Per step: EMBED, then per layer four phases (ATTN, OPROJ, MLP, DOWN), then HEAD; 66
barriers a token at `l1b`. A phase's commands are written together; the next phase starts
only after one done token has arrived for every command issued. A barrier sits only where
data must be complete in a store (the engine's activation RAM, the block state `h`, the
K/V image); everything else is carried by streams and in-order command execution. The K/V
append of `(s, l, j)` is acknowledged by the memory before the frame of `(s, l, j)` is sent
to attention, so a frame's tail includes the current token. After the last step the
sequencer sends END to every unit, collects their counters and writes the status block.
`model/dk_graph.py` writes the command list; the sequencer's table is generated from it.

## 5. Memory plan

Every buffer is on HBM (no DDR master), in exactly 32 masters, the platform's limit for one
kernel, each alone on its pseudo-channel (`dk_pack.hbm_map`, map `m2` at `l1b`):

| Buffer | Channels | Holds |
|---|---|---|
| `w_0` .. `w_13` | HBM[0] .. HBM[13] | weight streams |
| `sba` | HBM[14] | embedding table, forced tokens, norm gains, `kvtab` (per layer and KV head: descriptor template, key and value scales) |
| `sbb` | HBM[15] | rotary table rows for the call, status block, probe dump |
| `w_14` .. `w_21` | HBM[16] .. HBM[23] | weight streams |
| `kv_0` .. `kv_7` | HBM[24] .. HBM[31] | the K/V images of KV head `j` for all 16 layers |

Row `r` of a matrix goes to weight port `r mod 22`; rows are padded with zero rows to a
multiple of 22, and each row carries a 32-byte header (row index, exponent, matrix, layer,
input length, magic) so that a misaligned stream is an error, not garbage. Each port holds
the matrices in execution order, so one token reads every port front to back: 1,176,598
beats a port, 37,651,136 bytes a port, 828,324,992 bytes over the 22 ports
(`model/test_dk_l1b.py`). A K/V image is the attention unit's own format: centroids, page
headers, key and value regions, a sink page, and a raw tail of 2,080-byte pages of 16
tokens.

## 6. Interface of a call

**Arguments**, in the order of the top (`hw/tapa/gen/kernel_l1b/dk_top.h`): `n_steps`,
`pos0`, `tok0`, `mode` (bit 0 sparse attention, bit 1 4-bit activations, bit 2 forced
tokens), `probe` (0, 1 or 2), `eos` (read, never stops the call), `attn_frames`,
`attn_dense`; the buffers `w_0` .. `w_21`, `kv_0` .. `kv_7`, `sba`, `sbb`; then the scalars
TAPA needs once per task port: `attn_frames_u`, `attn_dense_u` (the attention units'
copies), `probe_w` (the probe writer's), `kv_bytes_rmux` (u32), `kv_bytes_mem`,
`kv_bytes_app` (u64), `rmux_eng0`, `rmux_eng1` (each engine's index), `kv_cap`, the four
`hq_f0` .. `hq_f3` (one fixed-point exponent a layer for the fused Hadamard quantiser), and
the attention unit's operand table `opnd_base_0` .. `opnd_base_3` (u64), `opnd_bytes_0` ..
`opnd_bytes_3`. The register offsets are the tool's, read back from the bitstream with
`asp xclbin info` (`evidence/card_n2/xclbin_info.txt`).

**Refusals.** The sequencer refuses a call (status 1, no step run) when, among others,
`n_steps` is 0 or above 65,535 (512 with probes on), `pos0 + n_steps` exceeds `kv_cap` or
the context limit, a token is outside the vocabulary, or the frame count disagrees with
`n_steps`. One limit is outside the kernel's own checks: in dense mode the last position
must be at most 65,534, because a frame's tail length is a 16-bit descriptor field; the
host script refuses a longer dense call before it runs (`card/l1b_call.py`).

**Status block** (`sbb`, 4,096 bytes of u64): a magic word; the first refusal (code, unit,
layer, phase, step); steps done; progress at every barrier; loop-trip counters per phase;
per-port counters of the K/V memory tasks and routers; the call's scalars echoed; and the
clock words of a free-running cycle counter (`clk_cycles` for the call, `clk_phase` per
phase kind). Status codes: 1 call refused, 2 linear-engine row or run mismatch, 3 a
non-finite float, 4 a done token out of order, 5 a K/V write refused, 6 an attention
refusal, 7 a command refused, 8 a framing error, 9 a read outside its image.

**The error rule.** A command moves the same frames whatever its status: a unit with a
nonzero status writes a stub frame instead of data and makes no memory access; after the
first refusal the sequencer issues every remaining command as void, so every count in the
graph still holds, every FIFO drains and the call ends with the first refusal recorded.
`model/dk_graph.py` is the definition; its tests plant a refusal at every command, frame
and K/V request of toy calls (`model/test_dk_graph.py`).

## 7. Sparse attention

A sparse call reads a prompt image the host built: tokens before a boundary
(`64 floor((N - 1) / 64)` for an `N`-token prompt) in positional pages of 16, page 0 the
sink (always read), every other page a candidate with an int8 centroid (its mean key). Per
frame the attention unit scores the candidates against the queries, selects pages within
a budget given as tiers (a number of pages at each precision), and reads only those pages
plus the raw tail. The budget is a call value written into `kvtab`;
the two budgets of the evidence set are `B70` (the 16 best-ranked pages with 8-bit keys
and values, the next 54 at 4 bits) and `B140` (32 and 108) (`dk_pack.BUDGETS`). At most
4,096 candidates a frame (`dk_pack.N_CAND_MAX`), so 65,536 positions. A dense call on the
same image reads every page at 8 bits and equals the tail-only dense call bit for bit
(`model/test_dk_sparse.py`).

## 8. What "bit-exact" is measured against

The emulator defines the bits, and the hardware is held to it with no tolerance:

- every float operation in a declared order, rounded to nearest even and flushed to zero
  when subnormal; no fused multiply-add; `recip`, `rsqrt` and `sigmoid` bit-defined in
  `model/dk_fp.py`; the element-wise tasks multiply with their own integer function,
  because the HLS tool's multiplier gives zero where the definition gives the smallest
  normal for products just below it, and add with their own function too, so that open
  simulators can run them;
- a non-finite result is status 3 at that stage, never propagated;
- RMSNorm's sum of squares is 16 strided partial sums added in a fixed tree, which fixes
  `d_norm`'s order and its throughput;
- argmax by the integer key of the float bits, the lower id on equal keys.

The emulator's activation quantiser is the kernel's own, not bit-equal to Meta's (Meta adds
the zero point before rounding, picks the zero point differently and clamps the scale);
the hardware is checked against the emulator, not against Meta's arithmetic. How close the
two are is an accuracy question, measured on GPU emulators of the integer model
(`docs/evidence.md`). On the card, each call is compared with the reference run of a GPU
mirror of the emulator: every step's token, fed-back token, top two and appended K/V words,
the block inputs when the probes are on, and of the status block its status, step count and
echoed scalars. The quantisers' codes were not compared on the card (`docs/evidence.md`,
"What 'equal' means").

## 9. Two examples to check by hand

Both are tests of the emulator (`model/test_dk_funcs.py`, `test_worked_example_a_*` and
`test_worked_example_b_*`).

**(a) Activation quantiser, 4-bit mode.** `x = [-1.0, 0.5, 3.0, 0.0]`. The range includes
zero: `lo = -1.0`, `hi = 3.0`, `rg = 4.0`. `inv = 15 * recip(4.0) = 3.75` (exact).
`z = rne(1.0 * 3.75) = 4`. `x * inv = [-3.75, 1.875, 11.25, 0.0]` rounds to
`[-4, 2, 11, 0]`; adding `z` gives the codes `[0, 6, 15, 4]`. The scale is
`s = 4.0 * f32(1/15) = 0.266666680574417114...`.

**(b) One row of `lin` and `row_scale`**, at a test group size of 2 (the build uses 32):
weights `[3, -2, 7, -8]`, group mantissas `[40000, 50000]`, row exponent 20, activation
differences `[-4, 2, 11, 0]` from (a), activation scale 0.25. Group 0: `3(-4) + (-2)(2) =
-16`; group 1: `7(11) + (-8)(0) = 77`. `acc = 40000(-16) + 50000(77) = 3,210,000`.
`y = f32(3,210,000) * 0.25 * 2^-20 = 3,210,000 / 4,194,304 = 0.765323638916015625`, exact
because 3,210,000 is below 2^24.
