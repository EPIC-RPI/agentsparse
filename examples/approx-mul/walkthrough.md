# Walkthrough: the lower-OR approximate multiplier

One section per module (the hardware-style contract, rule G4). Read it beside
`model/approx_mul.py`: each module has one golden function there with its own tests.

The unit is an 8x8 signed multiplier. An exact multiplier forms 64 partial-product bits,
places bit `a[i] & b[j]` in column `i + j` (worth `2^(i+j)`), and adds every column with
carries. The approximate one keeps the partial products exact but, in the `K` least
significant columns, replaces the adders by one OR gate per column: if any bit in the
column is 1 the output bit is 1, and nothing carries out. A column holding `n` ones is
worth `n * 2^c` exactly and `2^c` approximately, so the product only ever loses value in
those columns, never gains. An optional constant `C`, added only when both operands are
non-zero, puts the lost value back on average.

There are two modules because there are two ordinary ways to form signed partial products,
and they put very different bits into the low columns:

```
mul_or_bw   two's complement, Baugh-Wooley array          (64 bits, 2 constant ones)
mul_or_sm   sign-magnitude: |a| * |b| unsigned, then sign  (64 bits + 3 negations)
```

The replay harness runs one cell per variant. `cells/gen/<name>.sv` is a generated copy of
one of these two modules with that variant's `K` and `C` written in (the cell contract lets
the core pass only `W`); `model/or_cells.py` makes the copies and their sidecars, and a
golden test fails if a copy is stale. The parameters of the reviewed modules themselves
come from `hw/rtl/gen/params.svh` (`asp regress --set K=6` tests another point).

Since the harness can set cell parameters (harness.md 0.3), `cells/param/mul_or_bw_kc.sv`
and `cells/param/mul_or_sm_kc.sv` are the same two modules with `K` and `CORR` as module
parameters: below the parameter list the text is the reviewed module's, and `C` is a
`localparam` looked up from `K` (the table of `approx_mul.correction`). `asp replay run` and
`asp replay eval` set them per point (`--grid K=2,4,6,8 --set CORR=0`), and every record
carries `K` and `CORR`. `tests/test_param_cells.py` checks the text against the reviewed
modules and the twins against the generated cells on all 65,536 pairs; the generated
copies stay because the cell- and core-scope cost records are made from them
(`scripts/replay_all.py`, `scripts/route_all.py`); the datapath scope and the accuracy
runs use the parameterised cells.

## mul_or_bw

**What.** `y ≈ a * b` for two's complement `a`, `b`, over the Baugh-Wooley array. Golden:
`mul_or_bw`.

**How.** Baugh-Wooley turns a signed product into a sum of only positive bits: row `j`
(for `j < 7`) is `a[6:0] & b[j]` with the inverted bit `~(a[7] & b[j])` on top; row 7 is
the inverted `~(a[6:0] & b[7])` with `a[7] & b[7]` on top; a constant with ones in columns
8 and 15 finishes the sum modulo 2^16. Each row is shifted to its columns once, by a
`generate` loop. The `always_comb` block walks the eight rows: the part of each row at or
above column `K` goes into `high_sum` through ordinary `+` (the synthesizer builds the
adder tree), the part below `K` goes into `low_or` through `|`. Because `high_sum` is zero
below column `K`, the final `high_sum + low_or` produces no carry there; it is a
concatenation. The correction `C` is the only thing that can carry into column `K`.

**Why it is shaped this way.** It is the framework cell library's truncated Baugh-Wooley
array (mul_trunc6, the cell `specs/spec_mul_trunc6.json` replays) with the dropped
bits OR-ed instead of discarded, so the two compare directly. The catch is what a small
negative operand does: -1 is `1111_1111`, so `a[6:0] & b[j]` is a full row whenever `b[j]`
is set. The low columns of a small-negative product are full of ones, the OR keeps one per
column, and the product falls far below the exact value (`-1 * -1` at `K = 6` gives
-257). Every product loses in the same direction, so in a dot product the losses add up
instead of cancelling. At `K = 8` column 7 also holds the two inverted bits, which are 1
when an operand is zero, so even `0 * b` becomes -128.

**Timing.** Combinational. Its testbench checks all 65,536 operand pairs at the point's
`K` and `C`.

## mul_or_sm

**What.** `y ≈ a * b` in sign-magnitude form. Golden: `mul_or_sm`.

**How.** `mag_a` and `mag_b` are the operands' magnitudes (`a[7] ? -a : a`; eight bits are
enough because the magnitude of -128 is 128 = `1000_0000`). Row `j` of the unsigned array
is `mag_a & mag_b[j]` shifted by `j`. The same `always_comb` walk as in `mul_or_bw` splits
the rows into the exact `high_sum` and the OR-ed `low_or`; `mag` is their sum plus the
correction, and `y` is `-mag` when exactly one operand is negative.

**Why it is shaped this way.** Small magnitudes have few one bits, so their low columns
rarely hold two ones and the OR rarely loses anything; the error is a shortfall of the
magnitude, so it has the sign of the product and cancels across a dot product whose terms
have mixed signs. The price is three conditional negations (two 8-bit, one 16-bit) that
the Baugh-Wooley form does not need.

**Timing.** Combinational. Its testbench checks all 65,536 operand pairs at the point's
`K` and `C`.
