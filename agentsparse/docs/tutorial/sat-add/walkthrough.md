# Walkthrough: sat-add

One section per module (contract hardware-style.md, rule G4). Read it beside
`model/sat_add.py`.

## sat_add

**What.** Adds two signed `DATA_W`-bit elements per transfer and clamps the sum to the
signed range (`SATURATE = 1`) or lets it wrap (`SATURATE = 0`, the baseline). Golden:
`sat_add`.

**Why this shape.** The exact sum needs `SUM_W = DATA_W + 1` bits, so both operands are
sign-extended to `SUM_W` before adding; the clamp is two comparisons against the range
ends and a three-way choice, all in `always_comb`. With `SATURATE = 0` the comparisons are
constant-false and synthesis removes them, which is why the baseline is a point of the
same module and not a second design. One output register (`valid_q`, `data_q`) makes it a
pipeline stage with the same handshake as a 5-stage pipeline's stage register: it takes a
new element when it is empty or being drained in the same cycle
(`in_ready = !valid_q || out_ready`), and `out_valid` comes straight from a register.

**Timing.** One cycle from an accepted input to the output; one element per cycle when
the output is not stalled. A stalled output holds the element and drops `in_ready`.
