# Walkthrough: topk-matvec

The unit computes y = W[:, sel] @ x[sel] where sel holds the K activations of largest
magnitude (ties: lower index). It never sorts. Activation magnitudes are small integers
(0..128 for int8), so counting how many activations have each magnitude tells you the
K-th largest magnitude T directly; a second look at the vector then keeps everything above
T and just enough of the elements equal to T. Read the modules bottom-up:

```
topk_matvec ── topk_select ── abs_mag
     │              ├──────── mag_histogram
     │              ├──────── threshold_scan
     │              └──────── select_filter
     │         (dense_select replaces topk_select when DENSE = 1)
     └──────── mac_lanes
```

The activation vector and the weight columns live in two synchronous RAMs outside the
unit (address in cycle t, data in cycle t+1). Golden model: `model/topk_matvec.py`, one
function per module, named in each module's header.

## abs_mag

**What.** |x| of one signed 8-bit activation. The result has MAG_W = 8 bits, unsigned, so
|-128| = 128 fits. Golden: `magnitude`.

**Why this shape.** Both passes need the magnitude of the activation coming out of the
RAM; one combinational module, instantiated once in `topk_select`, serves both (the two
passes never overlap).

**Timing.** Combinational.

## mag_histogram

**What.** N_BINS = 129 counters, one per magnitude 0..128. In a cycle where `in_valid` is
high, the counter whose number equals `in_mag` adds one. `clear` sets all counters to zero
at the start of a vector. A read port returns the count of the bin `rd_bin` names.
Golden: `histogram`.

**Why this shape.** Every bin is its own CNT_W = 13-bit counter with an "is this my
magnitude?" comparator; that is 129 small counters instead of one memory with a
read-modify-write hazard, and it is the whole state of the selector: 129 x 13 = 1,677
flip-flops whatever K is. This is where the design differs from the replaced insertion
list, whose state grew as 29 flip-flops per kept element. The read port is a 129-to-1
multiplexer, used only by the scan. The counter array is declared a register bank in the RTL
(hardware-style S9): it must be flip-flops, because `clear` empties all 129 counters in one
cycle, which no RAM does.

**Timing.** An input counted in cycle t is visible on `rd_count` from cycle t+1. One
magnitude per cycle.

## threshold_scan

**What.** Walks the histogram from bin 128 down, one bin per cycle, keeping `above` (how
many elements lie in the bins already passed). At the first bin where `above + count >= K`,
that bin is T and `take = K - above` is how many elements equal to T still belong to the
top K. Golden: `find_threshold`.

**Why this shape.** A serial walk needs one adder and one comparator. It visits only the
bins from 128 down to T; on the layer-10 activations T is small (the K-th largest int8
magnitude), so the scan visits most of the 129 bins, about 1 % of a pass over 5,632
activations. A parallel prefix over the bins would save those cycles at the cost of 129
adders; not worth it here.

**Timing.** `done` pulses (128 - T + 1) + 1 cycles after `start`; `thr` and `take` are
registered and held until the next scan.

## select_filter

**What.** In the second pass, for each element in index order: keep it if |x| > T; if
|x| == T, keep it only while fewer than `take` such elements were kept so far. Golden:
`select_keep`.

**Why this shape.** Going through the vector in index order and counting the ties is
exactly the tie rule "lower index wins": the first `take` elements equal to T are the
lowest-index ones. The kept count is then always exactly K (`above` elements above T plus
`take` at T), the same set the policy's stable sort keeps (`tie="low_index"`).

**Timing.** `keep` is combinational; the tie counter includes an element from the next
cycle. `clear` resets the counter before each vector.

## topk_select

**What.** The selector's sequencer. A state machine reads the vector from the activation
RAM twice: pass 1 (`S_HIST`) feeds every magnitude into the histogram; `S_HLAST` lets the
last one be counted and starts the scan; `S_SCAN` waits for it; pass 2 (`S_EMIT`) reads
the vector again and, one cycle after each address, `select_filter` decides whether that
element is emitted on `sel_en / sel_idx / sel_x`; `S_ELAST` decides the last element and
raises `done`. Golden: `topk_select`.

**Why this shape.** Two passes over a buffer the unit does not own (contract assumption 2)
replace any per-element storage inside the unit. The RAM's one-cycle read latency is
handled by registering "the data now arriving belongs to pass 1 / pass 2" (`count_q`,
`emit_q`) and its index (`idx_q`) beside the address, the same pattern as a pipeline's
valid bit. The selections leave on `sel_idx` in ascending index order, which is also the
order of the policy's list of selected indices.

**Timing.** start in cycle 0; pass 1 in cycles 1..N_IN; scan start at N_IN+1; pass 2 for
N_IN cycles after the scan's `done`; `done` = 2·N_IN + (128 − T) + 4 cycles after start
(`select_cycles`). At most one selection per cycle; the last in the `done` cycle.

## dense_select

**What.** The baseline's selector: one pass, emitting every (index, value) in order.
Golden: `dense_select`.

**Why this shape.** Same ports as `topk_select`, so the baseline is the same unit with the
selector replaced by an address counter (`DENSE = 1`): same column port, same MAC lanes,
every column read once, and none of the selector's area or passes.

**Timing.** `done` N_IN + 1 cycles after start; one element per cycle.

## mac_lanes

**What.** N_OUT multiply-accumulate lanes. When `in_valid` is high, lane i multiplies the
activation by row i of the column word and adds the product to its accumulator. `clear`
zeroes the accumulators. Golden: `mac_columns`.

**Why this shape.** Products are registered before the add, so the multiplier and the
adder are separate pipeline stages (the multiply sets the clock in the replaced design).
Accumulators are ACC_W = 8 + 8 + bits(K) wide, enough for K products of -128 x -128
without overflow.

**Timing.** A column accepted in cycle t is in `acc` from cycle t+2.

## topk_matvec

**What.** The top. `start` (when not busy) starts the selector and clears the
accumulators. Each selection reads its weight column (`col_req = sel_en`,
`col_addr = sel_idx`); the activation value waits one cycle in `x_q` for its column to
arrive, then both enter the MAC lanes. `done` is the selector's `done` delayed three
cycles (column read, product, add), so `out_acc` is final when it rises. `cols_read`
counts the columns read since reset. Golden: `topk_matvec`.

**Why this shape.** The only datapath state outside the children is one activation and
one valid bit, because the column RAM answers in exactly one cycle and nothing stalls
(contract assumption 4). With a real weight memory (latency, fewer bytes per cycle than a
column) this is the place where a request/response port and a small FIFO of pending
(x, index) pairs would go: the memory-path harness interface.

**Timing.** `vector_cycles` = selector cycles + 3: 2·N_IN + (128 − T) + 7 for the top-k
unit, N_IN + 4 for the dense baseline. The next `start` is accepted the cycle after
`done`.
