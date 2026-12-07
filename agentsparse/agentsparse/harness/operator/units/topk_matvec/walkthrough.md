# Walkthrough: op_topk_matvec, the operator slot's top-k matvec unit

The unit computes, for every activation frame x (5632 int8 values, one `down_proj` input
vector of TinyLlama), `y = W[:, sel] @ x[sel]` where `sel` holds the K activations of
largest |x| (ties: the lower index wins). It reads only those K weight columns from the
resident weights, so at K = 704 it moves 1/8 of the bytes the dense product moves. The
dense product is the same unit with `DENSE = 1`: every column, no selector pass. That is
the baseline.

It never sorts. An int8 magnitude is one of 129 values (0..128), so counting how many
activations have each magnitude (a histogram) gives the K-th largest magnitude T
directly, by walking the histogram from 128 down until the running total reaches K. A
second pass then keeps every element with |x| > T, plus the first `take` elements with
|x| == T, where `take = K - (count above T)`. Walking in index order is what makes "the
lower index wins" true. Golden model: `model/tkm.py`, one function per module, named in
each module's header.

Worked example (8 activations, K = 5): x = [2, -5, 0, 5, 1, -2, 5, 3]. The magnitude
histogram has bin 5 = 3, bin 3 = 1, bin 2 = 2, bin 1 = 1 and bin 0 = 1. Walking down: after
bin 5 the total is 3, after bin 3 it is 4, after bin 2 it is 6 >= 5. So T = 2 and
take = 5 - 4 = 1. The second pass keeps 1, 3, 6 (|x| = 5), 7 (|x| = 3), and index 0, the
first |x| = 2. Index 5, also |x| = 2, is dropped by the tie rule.
`model/test_tkm.py::test_worked_example` checks this example.

## How it is organised

```
op_topk_matvec ── tkm_front ── tkm_loader       input words -> buffer, |x| one per cycle
      │                ├────── asp_histogram    129 counters (library)
      │                └────── asp_kth_scan     walk bins -> (T, take) (library)
      ├────────── asp_ram_sdp (activation buffer, 2 slots x 176 words of 256 bits)
      └────────── tkm_back ─── tkm_select       pass 2: kept (index, x), index order
                       ├────── asp_fifo (selections, 16)
                       └────── tkm_fetch ── tkm_issue    column -> 4 requests of 16 beats
                                    ├────── asp_fifo (column activations, 16 = credit)
                                    ├────── tkm_mac      32 MACs, read-add-write
                                    ├────── asp_ram_sdp  accumulators, 64 x (32 x 28 bits)
                                    └────── tkm_drain    RAM -> 256 output beats
```

The design splits into two halves that work on different frames at the same time, like
two pipeline stages of a processor. The **front** takes frame f+1 off the input stream
into one slot of a two-slot activation buffer, builds its histogram and finds (T, take).
Meanwhile the **back** works on frame f in the other slot: it runs the second pass,
requests the kept columns, accumulates them and streams y out. A frame moves from front to
back through a one-entry hand-off (slot, T, take). The front loads a new frame only after
the back has taken the previous one, so it never overwrites the slot the back is reading.

Data layout (the operand signature, `model/tkm.py::SIGNATURE`):

- **Activations** arrive 32 per 256-bit input word, activation i in bits
  [(i % 32)*8 +: 8]: 176 words per frame, with `in_last` on the last word. The frame size
  is fixed, so the unit counts words and does not need `in_last`.
- **Weights** are column-major at `cfg_opnd_base[1]`. Column j is `w[:, j]` (2048 bytes,
  row 0 first) at byte offset j * 2048, which is 64 beats of 32 weights. Beat b of a
  column holds rows 32b .. 32b+31.
- **Results** leave as 256 output beats per frame, 8 int32 values per beat, y[0] first,
  little-endian, with `out_last` on each frame's last beat.
- **Configuration**: `cfg_user[15:0]` holds K and bit 16 holds DENSE. K = 0 or K >= N_IN
  reads every column, which is the injector's `vector_matvec` convention.

Why int32 is enough: every product is at most 128 x 128 = 2^14 in size, and there are at
most 5632 of them, so |y| <= 5632 x 2^14 < 2^27. The accumulators are ACC_W = 28 bits
(`config.derive`), and the output sign-extends them to 32 bits. No frame of any data can
overflow. The streaming statistics of the injector report a largest result of 313,683 on
TinyLlama (20 bits).

## tkm_loader

**What.** Takes one frame from the input stream. Each 256-bit word is written into the
activation buffer at {slot, word number}. In top-k mode the word is also kept in a
register that shifts down by one activation per cycle, and |x| of its low byte goes,
registered, to the histogram. `loaded` pulses with the last magnitude. In dense mode it
just writes one word per cycle.
Golden: `load_frame`.

**Why this shape.** The histogram counts one magnitude per cycle (a 32-wide histogram
would need 129 x 32 comparators). So the loader accepts the next word in the cycle it
sends the last activation of the current one, and the 5632 activations take 5632 cycles
with no bubble. Shifting the word, instead of picking activation j with a 32:1
multiplexer, keeps the path short. The magnitude is registered before it fans out to the
129 bin compares. `|-128| = 128` needs 8 unsigned bits, so the magnitude is MAG_W = 8
wide.

**Timing.** go in cycle 0, first word taken in cycle 1, `loaded` (registered) in cycle
N_IN + 2 = 5634 (dense: IN_WORDS + 1 = 177). Golden-timing: `loader_cycles`.

## The histogram (library asp_histogram)

*2026-11-23:* the unit's own `tkm_histogram` was lifted into the library as
`asp_histogram` (`docs/library.md`) and the unit now instantiates it with N_BINS = 129,
CNT_W = 13; what follows describes the same logic.

**What.** 129 counters of CNT_W = 13 bits, one per magnitude. In a cycle with `in_valid`,
the counter whose index equals `in_mag` adds one, and `clear` zeroes them all. A
combinational read port returns one bin's count. Golden: `histogram`.

**Why this shape.** Each bin is its own small counter with an "is this my magnitude?"
compare: 129 x 13 = 1,677 flip-flops, whatever K is. A RAM-based histogram would need a
read-modify-write forwarding path for runs of equal magnitudes. Only the scan uses the
read port, a 129:1 multiplexer.

**Timing.** A magnitude counted in cycle t is visible on `rd_count` from cycle t+1.

## The threshold scan (library asp_kth_scan)

*2026-11-23:* the unit's own `tkm_threshold` was lifted into the library as `asp_kth_scan`
(the same two stages, plus a `fewer` flag the unit leaves unused: its scan only runs with
1 <= k < N_IN) and the unit now instantiates it; what follows describes the same logic.

**What.** Walks the bins from 128 down, one per cycle. It keeps `need`: k minus the
elements in the bins already passed. At the first bin whose count is >= `need`, that bin
is T and `take = need`. Golden: `find_threshold`.

It works in two stages, like a two-stage pipeline:
1. The read pointer reads one bin per cycle (128, 127, ...), whatever has been decided.
2. The count read in the previous cycle, held in `cnt_q`, is compared with `need`. On
   "not yet", `need` drops by that count.

The read pointer runs one bin ahead of the decision. It stops at bin 0, where the walk
always ends because the bins hold N_IN >= k elements.

**Why this shape.** The first version did the whole step in one cycle: the 129:1 read
of the histogram, `above + count`, the compare with k, and the result driving the enables
of the bin and `above` registers. That is 10 logic levels. It met 300 MHz out of context
by 0.129 ns, but not inside the operator kernel (routed WNS -0.224 ns, the ten worst paths
of the link). Now the decision is one compare between two registers. The walk costs one
more cycle per frame. On the 50 captured layer-10 frames, T
is 4..21 (median 11) at K = 704, so the walk visits 108..125 bins: about 2 % of the
5632-cycle load it follows. A parallel prefix sum would save those cycles at the price of 129 adders.

**Timing.** done pulses (128 - T + 1) + 2 cycles after start (`threshold_cycles`). thr
and take are held until the next start.

## tkm_front

**What.** The front's state machine: IDLE, LOAD (loader running), SCAN (threshold
running), HAND (the hand-off (slot, T, take) offered to the back). Frames of a call
alternate between slots 0 and 1. The histogram is cleared with every frame's go.
Golden: `front_frame`.

**Why this shape.** The back holds at most one frame and the hand-off holds at most one,
so two buffer slots are enough. A third frame waits in HAND until the back takes the
previous one. Then the slot it will write is the one the back has just finished.

**Timing.** From a frame's go (the call's start, or the previous hand-off) to its
hand-off: N_IN + (128 - T + 1) + 5 cycles with the input always valid, or IN_WORDS + 2 in
dense mode (`front_cycles`). For frame 0 at K = 704 that is 5,745..5,762 cycles. Every
later frame's front runs while the back is busy with the previous frame.

## tkm_select

**What.** The second pass over the frame in the buffer, one element per cycle in index
order. It keeps |x| > T and |x| == T while fewer than `take` ties were kept (dense keeps
all). Each kept (index, x) is pushed into the 16-entry selection FIFO, and the pass waits
while the FIFO is full, whether or not the current element is kept. Golden:
`select_pass`.

**Why this shape.** The word being decided sits in a register (`cur_q`), and the buffer
always reads the word after it. When the current word's last element leaves, the next
word is already on `rd_data` and is copied into `cur_q`, so the pass never loses a cycle.
The buffer address depends on registers only. The first version pointed the address at
the next word combinationally, from the keep decision. That made a loop from the buffer
output, through the 32:1 lane multiplexer, |x|, the comparison with T and the advance,
back into the buffer address. Vivado synthesis missed 300 MHz on it by 0.223 ns, so it
was replaced (decision kept in this section as a negative result). For the same reason
the word shifts down one element per step (no lane multiplexer). The tie budget counts
down from `take` (no compare with take). The pass advances on the FIFO's registered room
alone, so the keep decision drives only the FIFO's push, not any enable. The kept count is
exactly K: all elements above T plus `take` at T. This is the policy's
`torch.sort(|x|, descending, stable)[:K]` (`model/test_tkm.py` checks it on tie-heavy
data, and the injector's `vector_matvec` is checked bit for bit on 6 frames x 6 values of
K).

**Timing.** Element i is decided in cycle 3 + i after go when the FIFO has room
(`select_cycles`).

## tkm_issue

**What.** For each selection it reads the column's activation and index. The activation
goes into the column FIFO; that transfer starts the column. Then the column's requests
follow: column j at `base + j * 2048`, 4 requests of 16 beats, one per cycle, all on tag 0.
Golden: `column_requests`.

**Why this shape.** One tag means the memory returns beats in request order. So the
accumulator side can count beats (beat b of column c) and needs no tag bookkeeping. The
column FIFO is the credit: at most 16 columns (64 requests, 1,024 beats) are in flight.
That is more than the 17 requests the port allows, and more than one round trip of beats
(about 90). So requests never wait on the unit, and a response always has its activation.
Requests are 512-byte aligned and so never cross a 4 KiB page.

**Timing.** A selection taken in cycle t gives its first request in t+2, then one per
cycle. A new column can start 5 cycles after the previous one (4 requests and the start).
Its 64 beats take 64 cycles, so issuing is never the bottleneck.

## tkm_mac

**What.** Each weight beat of the current column (32 int8 weights for rows 32b .. 32b+31)
is multiplied by the column's activation and added into accumulator word b of the
accumulator RAM. Golden: `mac_columns`.

**Why this shape.** 2048 accumulators would be 57,000 flip-flops as registers, so they
live in a RAM of 64 words x (32 x 28 bits). Each beat updates one word through four
stages:
1. Register the beat and read word b.
2. Register the 32 products while the word arrives.
3. Register the word and the products again. The word's register is the block RAM's own
   output register.
4. Add and write back.

Stage 3 exists for timing. Without it, the RAM's slow clock-to-output, the 28-bit add and
the route back to the RAM's data input were one path. All 40 worst routed paths were of
that kind once the scan was fixed: +0.345 ns at 300 MHz, +0.096 ns at 350 MHz. The same
word comes round again only 64 beats later (at least 4 for any supported size, which is
why a column must be at least 4 beats), so no forwarding path is needed. The frame's first
column writes the product instead of adding, which clears the RAM for free. `rsp_ready`
is "a column activation is present", which is always true when a beat can arrive, so the
unit never refuses a response.

**Timing.** A beat accepted in cycle t is in the RAM at the end of t+3. `idle` follows 4
cycles after the last beat.

## tkm_drain

**What.** Reads the 64 accumulator words in order, sign-extends each 28-bit lane to 32
bits, and cuts each 1024-bit word into four 256-bit output beats with the library's
`asp_width`. `out_last` is on the last beat. Golden: `drain_beats`.

**Why this shape.** The address looks one word ahead as the current word leaves, so one
beat leaves per cycle. This loop is short: it starts at the width adapter's lane counter
and `out_ready`, not at the RAM output.
The width adapter is the library's, the same one the memory-path and stream harnesses use.

**Timing.** First beat 2 cycles after go, then one per cycle: N_OUT x 32 / OUT_W = 256
beats (`drain_cycles`).

## tkm_fetch

**What.** Wiring and one multiplexer: issue, column FIFO, MAC, accumulator RAM and drain.
The RAM's read port belongs to the MAC except while `draining`. Golden: `fetch_frame`.

**Why this shape.** It keeps everything that touches the accumulator RAM in one place.
Draining one frame and accumulating the next never overlap, because the back sequences
them.

**Timing.** As its parts: first request 2 cycles after a selection is offered, sums
final 3 cycles after the last beat, first output beat 2 cycles after `drain_go`.

## tkm_back

**What.** The back's state machine: IDLE (take a hand-off and start the pass and the
MAC), RUN (count accumulated columns up to n_cols), FLUSH (wait for the MAC pipeline to
empty), DRAIN (stream y). It also holds the pass, the selection FIFO and `tkm_fetch`.
Golden: `back_frame`.

**Why this shape.** The frame ends when its K columns are accumulated, not when the pass
reaches index 5631. The pass may still be walking elements after the last kept one, so
the back stops it with the last column (`stop`). The first version only let the next go
restart it. An unstopped pass then outlived its call, and when the next call switched to
dense mode it pushed its remaining elements as selections. The OUT_BEATS = 2 testbench
caught this (requests for columns 60..63 before column 0). So the back's time is set by
the column fetches.

**Timing.** `back_cycles`, below.

## op_topk_matvec

**What.** The top. It decodes `cfg_user` (K, DENSE; K = 0 or K >= N_IN gives the dense
path), takes the weights' base from operand entry 1, starts the front, counts the frames
the back delivers, and pulses `done` the cycle after the last frame's `out_last`.
`cfg_frames = 0` gives `done` the cycle after `start`. Golden: `call`.

**Why this shape.** The call counter is all the per-call state. The front, the buffer
and the back carry the frames.

**Timing.** `call_cycles`, below.

## Cycles per frame

The back sets the pace at every K that matters. With the memory returning one beat per
cycle after a round trip L, one frame takes

```
period(K) = max( front , back )
front     = N_IN + (128 - T + 1) + 5                       = 5632 + scan + 5
back      = 6 + i0 + L + K * 64 - 1 + 6 + 256              = 64 K + L + i0 + 267
```

Each term:

- 6: from the hand-off to the first request. The pass needs 3 cycles for element 0, then
  the FIFO 1, the issue's start 1 and the request register 1.
- i0: index of the first kept element.
- L: the round trip.
- K x 64: every kept column's beats, one per cycle.
- -1: the last beat's own cycle.
- 6: the last beat to the first output beat. The MAC empties in 4, then drain go, then
  reading word 0.
- 256: the output beats.

After `out_last`, the back takes the next hand-off in the following cycle. A call of F
frames takes `front(frame 0) + sum of the F periods`, plus 1 for `done`. Worked numbers for
the full layer (N_IN = 5632, N_OUT = 2048), from `model/tkm.py`:

| K | back per frame (L = 6, i0 = 4) | bytes read per frame |
|---|---|---|
| 704 | 64 x 704 + 6 + 4 + 267 = 45,333 | 1,441,792 |
| 1408 | 64 x 1408 + 6 + 4 + 267 = 90,389 | 2,883,584 |
| dense (5632) | 64 x 5632 + 6 + 0 + 267 = 360,721 | 11,534,336 |

At 300 MHz, 45,333 cycles is 151 us per frame at K = 704, against 1.20 ms for the dense
baseline. These are cycle counts of the unit in simulation, not a measured speed. The
front (about 5,750 cycles) is hidden behind the back whenever 64 K + 267 > 5,750, which
means K >= 86. Below that the front sets the pace: one magnitude per cycle.

`model/tkm.py::back_cycles` and `call_cycles` are the exact version. They take each
column's index into account, plus the column-FIFO credit (column c starts at least 3
cycles after column c - 16 has left the FIFO). The testbenches require the simulated
cycle counts to equal them exactly under the ideal memory: `tb/tkm_front`, `tb/tkm_back`
and `tb/op_topk_matvec` at three small shapes, and `tb/op_topk_matvec/test_capture.py` on
real frames at full size. With the card's port (17 requests outstanding, about 90 cycles
round trip), 17 x 16 beats per 90 cycles is 3 beats per cycle of request capacity, so
the port's one beat per cycle is the limit and the formula holds with L of about 90.

Measured in simulation (`results/records.jsonl`, tier `sim_rtl`, real layer-10 frames,
every frame bit-exact). The table gives cycles per frame in steady state:

| K | ideal memory (L = 6) | card-port stand-in (17 outstanding, 86..94 cycles) | records |
|---|---|---|---|
| 704 | 45,329..45,333 | 45,416..45,419 | 2b469c, bf7f14 |
| 1056 | n/a | 67,943 | 001795 |
| 1408 | 90,385..90,389 | 90,467..90,477 | f5a9aa, 63103f |
| dense | 360,721 | 360,809 | 4cf8d3, 16a2be |

At K = 704 the dense baseline takes 7.94 times as many cycles as the unit, on the same
port model. The 8x of the bytes is not reached because each frame carries a fixed cost
of about 267 + L cycles. The stand-in is a request/response model with the calibrated
constants; it is not the harness's AXI memory model and not the card.

## Cost

The full size was built out of context on the U280 part (xcu280-fsvh2892-2L-e) with
Vivado 2023.2 (`results/records.jsonl`, tier `route_fpga`). After place and route:

| Clock | LUT | FF | BRAM tiles | DSP | WNS | dynamic | record |
|---|---|---|---|---|---|---|---|
| 300 MHz | 4,972 | 4,614 | 16.5 | 0 | +0.657 ns | 0.467 W | b301d4, 969067 |
| 350 MHz | 4,991 | 4,622 | 16.5 | 0 | +0.214 ns | 0.550 W | ac6963, 8b4ae3 |

*(2026-11-23: re-run after `tkm_front` took the library's `asp_histogram` and `asp_kth_scan`;
before it, 4,947 LUT / +0.728 ns at 300 MHz (3b7fbd) and 4,970 LUT / +0.470 ns at 350 MHz
(bb8abd), both retracted as superseded. The simulated cycles above are unchanged to the cycle.)*

The 350 MHz build is there for margin. Inside the operator kernel the routing costs about
0.35 ns more than out of context. The previous RTL routed at +0.129 ns out of context and
at -0.224 ns in the kernel. The three timing fixes cost about 500 LUT and 1,200 FF:
- the second accumulator-word and product registers in `tkm_mac`;
- the shift-down words in `tkm_select` and `tkm_loader`;
- the two-stage scan.

Synthesis per module at 300 MHz (not routed):

| Module | LUT | FF | BRAM tiles |
|---|---|---|---|
| tkm_mac (32 int8 multipliers in LUTs, 32 adders, 4 stages) | 2,999 | 2,007 | 0 |
| tkm_histogram | 584 | 1,677 | 0 |
| tkm_loader | 392 | 282 | 0 |
| tkm_select | 228 | 297 | 0 |
| tkm_threshold | 68 | 73 | 0 |
| accumulator RAM | 1 | 0 | 12.5 |
| activation buffer | 0 | 0 | 4 |

One build serves every K and the dense baseline. K and DENSE are per call, so the
baseline's cost is the same build. The selector proper (the front: loader, histogram,
scan) is 1,094 LUT and 2,067 FF in synthesis. That is the most a dense-only build could
save; no dense-only variant was built.

Timing history, kept as negative results:
1. The first `tkm_select` missed 300 MHz out of context: synthesis WNS -0.223 ns, routed
   -0.068 ns (record 0625fb, variant `select-lookahead`).
2. The one-cycle threshold scan met 300 MHz out of context (+0.129 ns, record 523832)
   but not in the kernel.

The `tkm_select`, threshold-scan and `tkm_mac` sections explain each fix.

## What the shell must provide

The port list is exactly the operator slot's (`docs/design/operator-slot.md`, contract `harness.md`, "operator").
Weights are at `cfg_opnd_base[1]`, 4 KiB aligned, column-major. The unit never reads
`cfg_opnd_bytes` or operand entry 0, and never uses `in_last` or `rsp_last`.
Sources: `hw/rtl/*.sv` plus `asp_fifo`, `asp_ram_sdp` and `asp_width` from the harness
library. Include directory: `hw/rtl/gen` (`params.svh`, `mp_params.svh`).
