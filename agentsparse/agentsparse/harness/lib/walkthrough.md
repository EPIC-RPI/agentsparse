# Harness library walkthrough

Two storage modules every harness and every unit may use instead of vendor primitives
(hardware-style S9), written in the shape that Vivado infers as RAM, so a unit that uses
them synthesizes on both targets; and one stream-width adapter. On ASAP7 (`docs/asic.md`
section 5) `asp_ram_sdp` becomes an SRAM macro by default and `asp_fifo` becomes flops. A
study that needs another port shape (byte enables, a read enable) writes its own memory
module in the same template (S9 (d)); on ASAP7 that module becomes flops, not a macro.

## asp_fifo

**What it does.** A synchronous first-word-fall-through FIFO: the oldest entry is on
`pop_data` whenever `pop_valid` is high, so a consumer can look at the head before it
decides to pop. `count` is the registered occupancy.

**Why this shape.** A head that is visible without a pop is what stream joins and request
assemblers need (look, decide, then take). Storage is a plain array read at the read
pointer; on FPGA it becomes distributed RAM, in ASAP7 flops plus a read mux. Pointers and
count are the only reset state. `DEPTH` must be a power of two so the pointers wrap for
free.

**Timing.** A push in cycle t is visible at the head in cycle t+1 (1 cycle). Push and pop
in the same cycle are both legal at any occupancy except a push into a full FIFO.

Golden model: `model/asp_fifo.py::fifo_trace` (cycle by cycle).

## asp_ram_sdp

**What it does.** A simple dual-port RAM: one write port, one read port with a registered
output. The word at `rd_addr` appears on `rd_data` one cycle later; reading the address
being written in the same cycle returns the old word.

**Why this shape.** The registered read is what lets Vivado choose block RAM (or URAM for
large tables) and keeps the read path short; no reset on the array or on the output
register, since either would block the inference.

**Timing.** 1 cycle from `rd_addr` to `rd_data`; a write lands at the clock edge.

Golden model: `model/asp_ram_sdp.py::ram_trace`.

## asp_width

**What it does.** Re-cuts a framed stream between widths, lane 0 in the low bits: packs
`K = OUT_W / IN_W` words into one (a frame that ends inside an output word fills the rest
with zeros), serialises one word into `K = IN_W / OUT_W`, or wires through when the
widths are equal. The memory-path units use it to reach the declared consumer width `OUT_W`;
the memory-path drain uses it to write wide output beats back as read beats.

**Why this shape.** One module for all three directions keeps every unit's output and the
drain's input the same few lines. Packing registers the output word (a 512-bit word is
not left combinational into the consumer); its input is ready whenever the output word is
free or leaving, so `in_last` (in most units a 32-bit comparison) stays off the ready
path. Serialising needs no data register: the input word is held by its producer while a
lane counter walks it.

**Timing.** Packing: 1 cycle from the word that completes an output word to `out_valid`,
one input word per cycle. Serialising and equal widths: combinational, one output word per
cycle.

## asp_histogram

**What it does.** First pass of a histogram top-k: one counter per value 0..N_BINS-1;
while a frame's magnitudes stream past (one per cycle, `in_valid`), the counter whose index
equals the value counts up. `clear` empties every counter. A combinational read port
(`rd_bin -> rd_count`) is what `asp_kth_scan` walks.

**Why this shape.** Lifted from the operator harness's top-k unit. Each bin is its own
counter, so counting never stalls and needs no read-modify-write of a RAM; the price is
N_BINS x CNT_W flops (a few hundred for 16 bins of 8 bits). A value at or above N_BINS
(N_BINS not a power of two) is counted nowhere, and its bin index reads 0. Counts wrap at
CNT_W bits: the instance sizes CNT_W for the frame's element count.

**Timing.** A value counted in cycle t is visible on the read port from t+1.

Golden model: `model/asp_histogram.py::histogram`.

## asp_kth_scan

**What it does.** From the histogram, the k-th largest value `thr` and `take`, the number
of elements equal to `thr` that belong to the top k. It walks the bins from the top down,
one per cycle, until the bins passed hold k elements. `k = 0` stops at the top bin with
`take = 0`; more k than elements counted ends at bin 0 with `fewer` set (everything is in
the top k).

**Why this shape.** Two stages: a bin is read in one cycle and its count registered, the
next cycle compares that registered count with the elements still needed (`need_q`,
itself a register). The decision is one compare between registers with no adder in front
of it: the copies that added and compared in one cycle missed 300 MHz once inside a card
kernel (the operator unit's timing fix, kept here). The original walked bin 0 forever when
k exceeded the elements; this one stops and says so.

**Timing.** `done` pulses (N_BINS - thr) + 2 cycles after `start`
(`model/asp_kth_scan.py::scan_cycles`): the bins visited plus the count register and the
`done` register.

Golden model: `model/asp_kth_scan.py::kth_scan`.

## asp_tie_select

**What it does.** Second pass: a stream filter that keeps, in arrival order, every element
whose magnitude is above `thr` and the first `take` elements equal to it, and drops the
rest. `load` (between frames) sets `thr` and the tie budget. With the two modules above it
keeps exactly the k largest magnitudes of a frame, ties to the earlier element.

**Why this shape.** The tie budget counts down (no comparison with `take`), and the
output is one register, so the keep decision drives the output register's load but no
ready: `in_ready = (!out_valid || out_ready) && !load`.

**Timing.** 1 cycle from an accepted element to its offer; one element per cycle.

Golden model: `model/asp_tie_select.py::tie_select`.

## asp_burst_cut

**What it does.** Cuts one contiguous read (a beat-aligned byte address and a length in
beats) into requests of at most MAX_BURST beats that never cross a PAGE_BYTES boundary
(4 KiB for AXI), issued in address order, and holds a request back while MAX_OUT requests
are outstanding: issued, their completion not yet pulsed on `cpl` (the caller pulses it,
typically on a request's last response beat).

**Why this shape.** The cut is the arithmetic the harnesses wrote inline six times
(`min(MAX_BURST, beats left, beats to the page end)`), lifted from the standalone copy
in the sparse-attention study. `req_valid` depends on registers only (the beats left and
the outstanding count), never on `req_ready`. PULP's `axi_burst_splitter` is a different
block (it turns bursts into single beats). What a full read master also needs and this
does not do (PULP iDMA's legalizer does): byte-granular, unaligned transfers and the AXI
protocol itself; here addresses are beat-aligned and the caller speaks AXI.

**Timing.** First request offered 1 cycle after the command is accepted, then one per
cycle while `req_ready` is high and fewer than MAX_OUT are outstanding.

Golden model: `model/asp_burst_cut.py::bursts`.

## asp_fx_stream

**What it does.** Puts a valid/ready stream on one of the two serial fable5_llm units
vendored unmodified under `third_party/fable5_llm/`: `fx_recip` (`RSQRT = 0`, 1/x) or
`fx_rsqrt` (`RSQRT = 1`, 1/sqrt x). An input `(in_v, in_p)` stands for `in_v * 2^-in_p`;
the result `(out_r, out_e)` for `out_r * 2^-30 * 2^out_e`.

**Why this shape.** The units take a `start` pulse and drop any `start` that arrives while
they are busy, without saying so; a stream datapath (an RMSNorm, a softmax divide) needs
back-pressure instead. Two flags do it: `busy` (a job is in the unit) and `held` (its
result waits for `out_ready`). `in_ready` is high only while the unit is idle and the
result slot is free or being emptied in the same cycle, so every start is taken. There is
no payload register: a unit keeps `r_out`/`e_out` unchanged from `done` until its next
start, and the next start waits until the result has left (the property file proves the
payload stable while stalled). The unit's datapath and its error are the vendored cell's
(data sheets `fx_recip`, `fx_rsqrt`); `in_v = 0` has no result.

**Timing.** 23 cycles (recip) or 32 (rsqrt) from the input transfer to `out_valid`: the
unit's 22 or 31 from start to done, and one for `held`. With a ready sink one result every
23 or 32 cycles; the next input is taken in the cycle the result leaves.

Golden model: `model/asp_fx_stream.py::fx_stream`.

## asp_silu

**What it does.** SiLU, `y = x * sigmoid(x)`, for one Q12 input a cycle (21 signed bits,
`|x| < 256`), with an output as wide as the input, so it never saturates. It is ours,
written for the gate inputs a Llama MLP produces (Llama-3.1-8B: -28.0 to +23.4 measured),
which the vendored `fx_silu` clips at +7.99976.

**Where the method comes from.** The arithmetic is the vendored `fx_silu`'s (fable5_llm,
Corey Hahn, MIT): a sigmoid table of 257 Q15 knots at `-16 + k/8`, the argument clamped
into [-16, 16), the segment index the top 8 bits of `x + 16` and the fraction the 9 below,
the interpolation `a + ((b - a) * frac + 256) >> 9`, then `x * sigmoid` shifted down 15
bits rounding half away from zero. Two changes: the knots are not capped at 32767 (the
top ones are 32768, exactly 1.0, so `silu(x) = x` for `x >= 16`), and the output keeps 21
bits (`|silu(x)| <= |x|` for `x > 0` and `silu(x) >= -0.28`, so no clip is needed). Below
`x = 8` the two cells give the same integers (`model/test_asp_silu.py`).

**Why this shape.** Five registered stages, each one step of the law: (1) clamp and split
`x`, with the table word read by `asp_rom` in the same cycle; (2) the interpolation
product; (3) the sigmoid; (4) `x * sigmoid` (one DSP); (5) the rounding shift. The whole
pipeline stalls while the output is held (`in_ready = !out_valid || out_ready`). `asp_rom`
reads every cycle and has no enable, so its address is the next value of stage 1's index:
while stalled it re-reads the index stage 1 holds, and the word stays aligned with stage 1.
The gate product `silu(g) * u` is left to the datapath: `u` comes in the linear layer's own
format, which is not this cell's to fix.

**Error.** At most 1.90 LSB of Q12 (4.6e-4) against `x / (1 + exp(-x))` over all 2^21
inputs, 0.023 LSB on average; 0.0074 LSB outside the table. The stated bound (0.5 LSB of
rounding plus the interpolation and the knots' rounding, times `|x|`) is at most 2.5 LSB and
holds at every input (`model/asp_silu.py::error_bound`).

**Timing.** 5 cycles from an accepted input to its output; one result per cycle with a
ready sink.

Golden model: `model/asp_silu.py::silu_w`.
