# Design rationale of the decode kernel

The framework's second end-to-end design is a decode kernel for a small LLM on the Alveo
U280, written by coding agents with this framework's tools. This page gives its
architecture and the reasons behind each choice. It is not a results page.

**Status.** The kernel's card runs equal their references bit for bit on the compared fields, at about 295 MHz.
Its sources are in [`examples/decode-kernel/`](../../../examples/decode-kernel/README.md),
a frozen snapshot; the framework's
[roadmap](../ROADMAP.md) carries the current state.

**What it is not.** The architecture follows published prior work in outline: a streamed
matrix-vector engine fed from HBM, and a K/V cache in HBM read by an attention unit (see
[related work](related-work.md)). It claims no more than that it was built and checked with
these tools. It was written from the model's mathematics and the card's resources; no
third-party accelerator source was used.

## Scope

- **Model.** Llama-3.2-1B (16 layers, hidden width 2,048, MLP width 8,192, 32 query heads
  over 8 KV heads, head width 64, vocabulary 128,256), in Meta's published SpinQuant export:
  4-bit weights with group scales, an 8-bit LM head, 8-bit per-token activations.
- **Work.** Decode only, batch 1, greedy (argmax) token selection. The prompt's K/V state is
  built off the card and loaded as an image.
- **Context.** Up to 65,536 tokens, with a sparse attention mode for long context.
- **Card.** One U280, HBM only.

## One reference defines the bits

A NumPy emulator defines every operation of the quantised model: its data types, its
order of operations, its rounding, and its error paths. The hardware, the C simulation, the
memory images and the checks all derive from it, and the same code runs at a toy size and
at the 1B size.

- **Why.** An agent-written design needs a definition that is executable, so that every
  claim of correctness is a comparison, not a reading. Bit-exactness, rather than a
  tolerance, makes a single flipped bit a failure, and keeps an error in the hardware from
  hiding inside an error budget.
- **Consequence.** No result depends on a vendor maths library. The inverse square root,
  the reciprocal, the sigmoid and the attention exponent are bit-defined tables or
  fixed-point cells with a NumPy twin. Float adds and multiplies use the HLS tool's
  operators in a declared order, with no fused multiply-add and subnormals flushed to zero
  as part of the definition.
- **Known risk.** Kernel and emulator derive from the same reading of the model's format; a
  misread convention would pass every card check. A GPU mirror of the integer model and
  Meta's own reference reduce this risk without removing it.

## Integer where the bytes are

Every linear layer is exact integer arithmetic: 4-bit weight codes, 8-bit activation codes,
integer group scales, and one scaling step per output row. The accumulator is 48 bits wide;
the widest row (8,192 inputs) needs 41, so the width is proven, not tuned. The 8-bit LM
head runs on the same 4-bit lanes as two nibble passes, so the engine has one lane type and
the head's byte count stays that of an int8 matrix.

The SpinQuant recipe applies a Hadamard rotation inside the MLP. The kernel replaces the
floating-point rotation with a fixed-point one fused with the activation quantiser: a
24-bit input with full bit growth measured at the accuracy noise floor on a GPU emulation
of the integer model, and the unit took about 37k LUT against about 99k for the
floating-point transform and quantiser it replaced.

## Port-bound by construction

- **Weights.** The weights are read once per token as sequential streams, striped by
  output row over 22 HBM pseudo-channels. Each port feeds its own group of 64 four-bit
  multiply lanes with a private copy of the activation vector, so nothing but a slow
  broadcast connects the groups and each runs at its port's pace. The engine never gathers,
  skips or reorders rows. Row counts that 22 does not divide are padded with zero rows, so
  one counter sequences every port.
- **Why.** On this card a sequential 16-beat stream runs at about one beat a cycle per
  port, and scattered reads at a fraction of that ([U280 memory](u280-hbm.md)). Decode at
  batch 1 is bound by bytes per token, so the design makes every byte a sequential beat.
- **K/V cache.** The other 8 pseudo-channels hold one KV head each. Two copies of the
  attention unit serve them, each owning four ports.
- **Small tables.** The embedding rows, the norm gains, the rotary table, status words and
  probe output are served by two small-buffer masters shared by several tasks.
- **Why 22 and 2.** The shell allows at most 32 HBM masters per kernel: 22 weight ports, 8
  K/V ports and 2 small-buffer masters fill it exactly. Capacity is not the constraint: at
  65,536 tokens the plan uses about 2.2 GB of 8 GiB.

## A task graph of HLS and RTL

- **RTL** for the units that carry the traffic: the linear engine's lane groups and the
  attention unit. There, bytes per cycle and LUT per lane decide the result, and exact
  widths and bit slicing are easier to state and check in RTL.
- **HLS C++** for the float element-wise stages and the control: norm, quantisers,
  rotary embedding, SwiGLU, row scaling, attention output normalisation, argmax and the
  sequencer. Their risk is the order of arithmetic, which C++ compiled with an ordinary
  compiler lets the emulator check directly. The element-wise tasks share 8 lanes across a
  16-float stream word, which cut their area and the size of their pipeline enable nets.
- **TAPA** joins them as one task graph. The framework's floorplanner, its export of RTL
  units as TAPA tasks, and its stall harness all target that flow. Under TAPA a custom-RTL
  task cannot own a memory-mapped argument, so the RTL units reach memory through FIFO
  pairs and HLS memory tasks.
- No RTL-against-HLS argument is made: each unit took the form whose checks existed.

## The decode loop runs on the card

One kernel call runs N decode steps with token feedback on the card: embed, then per layer
seven phases (norm and quantise, QKV projection, rotary embedding and K/V quantisation,
attention, output projection, MLP, down projection), then the LM head and argmax. A
sequencer task issues phase commands and waits for each unit's done token. The K/V append
of step s must be visible to step s+1 of the same layer, and the sequencer enforces it.

- **Why.** A host dispatch costs microseconds and a token has more than a hundred phases;
  sequencing on the card removes the host from the loop and keeps the host code to packing
  images and reading results.
- **Observability.** A run-time probe level writes block inputs and quantiser codes for a
  comparison with the emulator, and cycle counters per phase and per unit sit in the status
  words. A record made with probes on carries no timing.

## Sparse attention for long context

Per frame (one KV head of one layer at one step, with its four queries), the attention unit
reads page summaries (centroids of 16-token pages), selects pages within a budget, and
reads only those pages plus the raw tail of recent tokens. Keys are int8 with one scale per
channel per KV head, calibrated on data; values are int8 with a scale per token. A dense
mode in the same bitstream reads every page.

- **Why.** At long context the K/V bytes per token outgrow the weight bytes. Reading
  summaries and selected pages makes the per-token cost grow with the number of pages and
  the budget rather than with every token of context.
- **Limits by design.** 4,096 candidate pages of 16 tokens make 65,536 tokens the context
  limit of this build. In dense mode the last position must be at most 65,534 (a frame's
  tail length is a 16-bit field); the kernel does not check this itself, the host script
  refuses such a call.
- **Revision.** Cycle counters showed that attention was bound by the engine's page
  selection, not by memory. The selection was rewritten (two tier boundaries per radix pass,
  8-bit digits); the same pages are read, so the change is bit-neutral.

## What the evidence covers

The card evidence set covers contexts of 16 to 65,535 positions at two page budgets, each call
equal to its reference on every compared field (each step's token and top two, block
inputs where probed, the appended K/V; the quantisers' codes were not compared on the card). Not covered on the card: budget tables with more
tiers than lanes, other budgets and deliberate ties at a selection boundary (unit
simulation only), and the fault cases (run on earlier bitstreams and in simulation, not on
this one). Accuracy figures for the model come from GPU emulators of the same integer
model, not from this bitstream.

## Limits

- One model (a 1B decoder), one card (U280, HBM only), one toolchain (Vitis and Vivado
  2023.2.2 with TAPA 0.1.20250815). Larger models, other cards and batch sizes above 1 were
  not designed for.
- Decode only: the prompt state is built off the card, and no prefill path exists.
- The choices above were made for this kernel's bottleneck (bytes per token at batch 1);
  they are reasons, not general rules.
