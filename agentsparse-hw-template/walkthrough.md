# Walkthrough: sparsify_unit (rtl worked example)

One section per module, headed by its name (the hardware-style contract, rule G4). Each
says what the module does, why it is shaped this way, and its timing in cycles. Read it
beside `model/sparsify.py`: every module has one golden function there with its own test.

The unit takes a stream of signed `DATA_W`-bit elements and zeroes every element whose
magnitude is below `threshold`, flags the survivors, and counts them. The hierarchy:

```
sparsify_unit          wiring only
├── keep_filter        one registered stream stage
│   └── abs_mag        combinational magnitude
└── kept_counter       counts kept output transfers
```

## abs_mag

**What.** The magnitude of one signed element. Golden: `magnitude`.

**Why this shape.** The output is `MAG_W = DATA_W + 1` bits. The most negative value,
`-2^(DATA_W-1)`, has magnitude `2^(DATA_W-1)`, which does not fit in `DATA_W` signed
bits: negating it in `DATA_W` bits gives it back unchanged. Widening by one bit first
makes the negation exact, so this value always survives any representable
threshold (the golden model tests exactly that).

**Timing.** Combinational. Its testbench checks every `DATA_W`-bit value.

## keep_filter

**What.** One pipeline stage on a ready/valid stream: compare the magnitude against the
threshold, pass or zero the element, and set `out_keep`. Golden: `keep_filter`.

**Why this shape.** One output register (`valid_q`, `data_q`, `keep_q`) with next-state
logic in `always_comb`. The stage accepts a new element when the register is empty or
being drained in the same cycle (`in_ready = !valid_q || out_ready`), so it sustains one
element per cycle under no backpressure and never drops or duplicates under
backpressure. `out_valid` comes straight from a register, so it never depends on
`out_ready` combinationally (rule S6); `in_ready` does depend on `out_ready`, which is
allowed (ready to ready).

**Reset.** All three registers reset (`RESET_OUTPUTS`: nothing held, data and keep
zero), so the outputs are defined from the first cycle and a gate-level comparison agrees
with the RTL from reset. The simulator starts every register at a seeded random value, so
a reset that is missing or wrong fails: the testbench resets the stage while it holds an
element behind a stalled sink (*Bench.reset_mid_activity*) and checks the outputs and the
next stream.

**Timing.** 1 cycle from an accepted input to the output; 1 element per cycle sustained
(the throughput test in `tb/sparsify_unit/` measures 1.0 cycles per element). Under
back-pressure the timing golden function `stage_timing` gives the cycle of every input
and output transfer for a pattern of input gaps and output stalls; the testbench drives
seeded patterns (*agentsparse.verify.cases*) and requires those exact cycles, which is
what tells `!valid_q || out_ready` from `!valid_q && out_ready` (a stage that refuses an
element while empty and stalled is still bit-exact, only slower).

## kept_counter

**What.** Counts the output transfers whose keep flag is set. Golden: `kept_count`.

**Why this shape.** It observes the stream (`in_valid && in_ready && in_keep`) and never
drives it, so it adds no logic to the handshake path. `COUNT_W` bits, wrapping.

**Timing.** The count includes a transfer from the cycle after it happens.

## sparsify_unit

**What.** The top: `keep_filter` on the data path, `kept_counter` watching its output.
Golden: `sparsify_stream`.

**Why this shape.** Wiring only, so the two behaviours (filter, count) are tested and
reviewed separately, and the top's testbench checks their composition and measures
throughput.

**Timing.** As `keep_filter` (`stage_timing`, checked under seeded gaps and stalls);
`kept_count` lags the last output transfer by one cycle and returns to zero on reset.
