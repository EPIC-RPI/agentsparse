# Walkthrough: threshold-sparsify

A stream of signed DATA_W-bit elements goes in; the same stream comes out with every
element whose magnitude is below `threshold` replaced by zero, a keep flag beside each
element, and a count of the survivors. Each module below has one golden function in
`model/sparsify.py` and its own testbench under `tb/`.

## magnitude_gate

**What.** One element in, one element out: the element itself when `|in_data| >=
threshold`, zero otherwise; `keep` says which. Golden: `sparsify.gate`.

**Why this shape.** The magnitude is computed one bit wider than the element. A DATA_W-bit
two's-complement number has one more negative value than positive ones, so `|-2^(DATA_W-1)|`
needs DATA_W+1 bits; with the wider compare it is exact and that element always survives
(the threshold port is only DATA_W-1 bits). The whole gate is one negation, one compare
and one multiplexer, all in a single `always_comb`.

**Timing.** Combinational: zero cycles. The output is valid whenever the input is.

## kept_counter

**What.** Watches a stream (`in_valid`, `in_ready`) and adds one to `count` for every
transfer whose `in_keep` is set; `clear` restarts at zero. Golden: `sparsify.count_kept`.

**Why this shape.** The next count, `count_d`, is computed in `always_comb` (hold, clear,
or add one); the `always_ff` only resets `count_q` or loads `count_d`. The counter takes
valid and ready separately, rather than a precomputed "fire", so the parent needs no logic.

**Timing.** 1 cycle: `count` includes a transfer from the clock edge that accepts it.

## sparsify_top

**What.** Wiring only: the input stream passes through `magnitude_gate` to the output
stream, and `kept_counter` observes the output stream's transfers.

**Why this shape.** Valid passes forward and ready passes backward unchanged, so the unit
adds no buffering and never breaks the handshake (valid never depends on ready). If timing
ever needs it, a stream register goes between the gate and the output as its own module.

**Timing.** Combinational on the data path (an element leaves in the cycle it arrives);
`kept_count` lags each transfer by 1 cycle.
