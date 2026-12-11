# Walkthrough: dk-elem, the decode kernel's element tasks

One section per stage function, headed by its name (contract `hardware-style.md`, G4).
The C++ in `hw/hls/*.h` is the reviewed description; the RTL Vitis HLS generates from it
is verified, not reviewed: the C model against the golden vectors (g++ and Vitis C
simulation), then the generated RTL by Vitis C/RTL co-simulation and by `asp harness stall`
under back-pressure. Read it beside `model/dk_elem.py` (the task goldens) and the vendored
kernel functions `model/dkv_fp.py`, `model/dkv_emu.py`, `model/dkv_pack.py`.

Eight tasks, one Vitis top each (`hw/hls/<task>.cpp`, interface pragmas and one call):

```
d_norm    norm_task    -> norm_ok, norm_sumsq, norm_tree, norm_factor (rsqrt_own), norm_scale
d_quant   quant_task   -> quant_ok, quant_load, quant_params (recip_own, rne_own), quant_head,
                          quant_codes (rne_own)
d_swiglu  swiglu_task  -> swiglu_ok, swiglu_job -> swiglu_pair -> sig_eval -> sig_split
d_rope    rope_task    -> rope_ok, rope_table, rope_job -> rope_elem
d_rscale  rscale_task  -> rscale_ok, rscale_job -> rscale_row (i2f_own, ldexp_own)
d_state   state_task   -> state_ok, state_load, state_emit, state_add
d_argmax  argmax_task  -> argmax_ok, argmax_scan -> am_insert -> am_better
d_had     had_task     -> had_ok, had_stream -> had_in, had_wordp (had_inw), had_x1, had_sdf
                          (had_lanes), had_out (had_norm)
shared    dk_words.h: cmd_fields, done_word, status_of, lane_get, vec_last, stub_vec,
                      frame_bad, drain_vec, drain_acc
          dk_fp.h: b2f, f2b, ftz_bits, f_nf, fadd_own, fadd_z, fsub_z, fmul_own, fmul_z, f_key,
                   key_bits, f_isnan
          dk_own.h: recip_own, rsqrt_quot, rsqrt_isqrt, rsqrt_own, i2f_own, rne_own,
                    ldexp_own, sig_split, sig_eval
```

Every task is one invocation per kernel call (kernel contract C13): `<x>_task` reads S1
command words until END, answers each with one S2 done token (status 0; 3 a non-finite
result; 7 a refused command; 8 an input frame whose *last* is not where the count puts it),
and answers END with the number of commands it ran. **A command moves the same frames
whatever its status** (the study's design log, "frames whatever the status"): every input frame its
opcode names is read to its word with *last*, never to the count alone (`drain_vec` drops
what is left after a refusal or past the count), and every output frame it names is
written; a refused or misframed command writes a stub (one word, every bit 1, *last* set:
`stub_vec`), and a streaming output cut short by an early *last* ends with a stub word. Float
results are flushed to a signed zero when subnormal; a non-finite result is not
flagged at every operation but tested where it cannot be hidden: the last result of each
chain of adds and multiplies (a non-finite operand with finite others always gives a
non-finite result), and every value compared or rounded.

## cmd_fields

**What.** The fields of an S1 command word. Golden: `dk_elem.cmd_fields`.
**Why.** One decoder shared by every task (kernel C26).
**Timing.** Combinational.

## done_word

**What.** The S2 done token: value, unit, status, phase, layer; inst 0. Golden:
`dk_elem.done_word`.
**Why.** The fields dk_seq checks against the command it issued.
**Timing.** Combinational.

## status_of

**What.** A command's status from its framing and non-finite flags (8 before 3).
**Timing.** Combinational.

## lane_get

**What.** Lane `l` of a vector word. **Timing.** Combinational (a constant select in every
unrolled caller).

## vec_last

**What.** The *last* bit of a vector word, bit `32 W_E`. **Timing.** Combinational.

## stub_vec

**What.** The stub word of a vector stream: every lane `0xFFFFFFFF` (a NaN, never legal
data) and *last* set, the mark of kernel contract 3.9, point 9 (the one-word streams' stubs
are their marked words: S9 bit 63, S32 bit 255; S11's mark is bit 127 of a frame's last
row). It is the whole frame of a command that does no work (refused, void, a stub input
found before the first output word) and the last word of a streaming output whose command
ends with any status but 0. **Why.** A frame whose last word is this word is a stub
whatever its length, so a task that has already written words can still hand its consumer
a frame it will not use: an unmarked full-length frame after a status 8 was read as good
data downstream (a review). Zero-filling to the count was not taken: a
refusal's count is the thing that is wrong (the study's design log). **Timing.** Combinational.

## vec_stub

**What.** Whether a word is the stub word. Every reader tests the word that carries *last*:
a marked frame is a stub input (status 8) at the count's length too. **Why.** Length alone
misses the frames a streaming producer ends with the mark at the right length (an early
*last* inside the final word, a late *last*, a non-finite result). **Timing.** Combinational
(a 513-bit compare, on the reader's last trip).

## frame_bad

**What.** Whether the word that carried *last* was the count's final word. **Timing.**
Combinational.

## drain_vec

**What.** Reads and drops a vector stream's words up to and including the one with *last*:
a refused command's frame, or the words of a frame past its count. **Timing.** One cycle a
word.

## drain_chk

**What.** `drain_vec` that also says whether the frame was a stub input (its length against
the count, its last word against the mark). **Why.** d_norm reads its gain row without
using it when `h` was a stub or the factor is non-finite, and still owes the gain frame's
status (8 before 3). **Timing.** One cycle a word.

## drain_acc

**What.** The same for S11 acc rows (a refused SCALE). **Timing.** One cycle a row.

## b2f

**What.** The float a bit pattern holds (a reinterpretation). **Timing.** Combinational.

## f2b

**What.** The bit pattern of a float. **Timing.** Combinational.

## ftz_bits

**What.** The emulator's flush (`dkv_fp.ftz`): a subnormal result becomes the zero of its
sign. **Why.** Vitis C simulation runs the host's IEEE arithmetic, which keeps subnormals,
while the generated RTL's operators flush them: the explicit flush makes C simulation and
RTL agree with the emulator (the study's design log, R4). **Timing.** Combinational.

## f_nf

**What.** Whether a result is infinite or NaN (status 3). **Timing.** Combinational.

## fadd_own

**What.** `ftz(a + b)` in integer arithmetic: operands ordered by magnitude, the smaller
significand aligned with guard, round and sticky bits, added or subtracted, normalized
(leading-zero count), rounded to nearest even; a sum below `2^-126` (always exact: both
operands are multiples of `2^-149`) becomes the zero of its sign, an exact cancellation
`+0`, `-0 + -0 = -0`. Golden: `dk_elem.fadd`. **Why.** The tool's adder gives the emulator's
bits (the study's design log, R4), but it is vendor IP: its generated RTL instantiates a floating-point
core whose model Verilator cannot read, so `asp harness stall` (and any open-source flow)
cannot run a task that uses it. The own adder keeps every task's RTL plain Verilog.
**Timing.** Combinational before the tool balances it over about 3 cycles at 300 MHz.

## dk_reg

**What.** A register on a value inside a pipeline: a function of latency 1 that the tool
never inlines (its own register function, written out with the study's macros); the
identity in C. **Timing.** 1 cycle.

## fadd_align

**What.** The own adder's first half: special cases, ordering, alignment with guard,
round and sticky bits, the 28-bit add or subtract. **Timing.** 0 cycles (combinational).

## fadd_norm

**What.** The own adder's second half: carry-out or leading-zero normalisation, rounding
to nearest even, flush and overflow. `fadd_norm(fadd_align(a, b))` is `fadd_own(a, b)` bit
for bit. **Timing.** 0 cycles (combinational).

## fadd_reg

**What.** `fadd_own` with a register between its halves. **Why.** d_rope's rotation missed
300 MHz by 0.106 ns out of context in the kernel's TAPA build: 12 logic levels in the
adder's normaliser in the `rope_word` pipeline. The register splits the aligner and adder
from the normaliser; the bits are the same, the pipeline one cycle deeper, the interval
unchanged. **Timing.** 1 cycle plus the two halves.

## fadd_z

**What.** The add the tasks call: `fadd_own` (`FADD_OWN = 1`), or the tool's adder and the
flush (`FADD_OWN = 0`, the baseline). **Timing.** The adder's depth, 3 to 5 cycles (csynth).

## fsub_z

**What.** `ftz(a - b) = ftz(a + (-b))`, as `fadd_z`. **Timing.** As `fadd_z`, about 3 cycles.

## fmul_own

**What.** `ftz(a * b)` in integer arithmetic: the 24 x 24 significand product rounded to
nearest even, with one rule below the normal range: a product whose biased exponent is 0
before rounding and whose truncated significand is all ones gives `2^-126` (IEEE rounds it
up on the subnormal grid; the emulator keeps it), anything else below the range the zero
of its sign. Golden: `dk_elem.fmul`. **Why.** The tool's multiplier flushes those products
(exact values in `[2^-126 (1 - 2^-24), 2^-126 (1 - 2^-25))`) to zero: R4 fails for multiply
only, so multiply is an own function (`FMUL_OWN = 1`). **Timing.** Combinational before
the tool balances it (one multiplier, two DSP slices, and the rounding logic);
`directives.tcl` binds the significand product to the DSPs with three cycles
(`set_directive_bind_op -op mul -impl dsp -latency 3 fmul_own p`), which registers the
DSP's inputs: with HLS's default two cycles d_rope's path into the product missed 300 MHz
(the study's design log).

## fmul_z

**What.** The multiply the tasks call: `fmul_own`, or with `FMUL_OWN = 0` the tool's
operator and the flush (the R4 negative control). **Timing.** 4 cycles (csynth).

## f_key

**What.** The monotonic integer key of a float (C30): `-0 < +0`, keys order as floats.
**Timing.** Combinational.

## key_bits

**What.** The float bits of a key (the inverse of `f_key`). **Timing.** Combinational.

## f_isnan

**What.** Whether bits are a NaN. **Timing.** Combinational.

## recip_own

**What.** The binary32 nearest `1/x` (P2), by restoring division of `2^48` by the 24-bit
significand, the remainder as sticky bit, flushed; zero, subnormal or non-finite `x` gives
NaN. Golden: `dkv_fp.recip`. **Why.** Used once a vector (`d_quant`), so a bit-serial
divider: 25 subtract-and-compare steps, no multiplier. **Timing.** 25 cycles (`recip_div`,
II 1) plus a few.

## rsqrt_quot

**What.** `floor(2^80 / n)`, the division step of the emulator's rsqrt. **Timing.** 58
cycles (`rsqrt_qdiv`).

## rsqrt_isqrt

**What.** `floor(sqrt(d))` of a 58-bit `d`, digit by digit. **Timing.** 58 cycles: 29 trips at II 2
(the remainder update is a carried 59-bit subtract).

## rsqrt_own

**What.** The binary32 nearest `1/sqrt(x)` (P2): the emulator's integer method; the top 24
bits of `floor(2^40 / sqrt(n))` rounded by the next bit. **Why.** The emulator rounds with
an exact midpoint test; the exact value `2^40 / sqrt(n)` is a dyadic rational only when
`n` is a power of four, and then it is a power of two, so it never lies on a midpoint and
the next bit of the floor decides the same way (the study's design log). **Timing.** About 120
cycles, once a vector.

## i2f_own

**What.** An int48 to binary32, round to nearest even (P4). **Timing.** Combinational
before balancing (a leading-one detector and a shifter).

## rne_own

**What.** Round half to even of a float to an integer, saturated at +-1024 (P4).
`DEFECT = 2` plants round half away (negative control). **Timing.** Combinational.

## ldexp_own

**What.** `row_scale`'s `t = ftz(ldexp(s_x, -e))`: the exponent moved by `-e`; below the
normal range the zero of its sign, except a field of 0 with an all-ones significand, which
IEEE rounds up to `2^-126`; an overflow gives infinity (status 3). **Timing.**
Combinational.

## sig_split

**What.** From `u = (x + 16) * 32`, the table index `i = min(floor(u), 1023)` and `t = u - i`,
both exact from `u`'s bits (P3 step 2). **Timing.** Combinational.

## sig_eval

**What.** The table sigmoid (P3): 0 below -16, 1 from 16; else `y = y_i + t (y_{i+1} - y_i)`,
each step a flushed float operation, the table `hw/hls/gen/sig_table.h` (generated by
`model/gen_tables.py`, digest checked). `DEFECT = 3` plants an index one too high.
**Why.** The multiply by 32 is an exponent step (exact, so the same bits as the rounded
multiply). **Timing.** About 20 cycles: an adder, a table read, a subtracter, a multiplier and an
adder in series.

## norm_ok

**What.** NORM with `n` a power of two in `[16, D_MAX]`. **Timing.** Combinational.

## norm_sumsq

**What.** Pass 1: reads `h`, keeps it in `buf`, and accumulates the 16 partial sums of
contract 6.1, `p[c % 16] += x[c]^2` sequentially in `c`. **Why.** The contract's order fixes
16 partials, each updated once every 16 elements, so a trip takes 16 elements (`16 / W_E`
words) and its interval is the adder's recurrence (5 cycles: the adder and the flush) or
`16 / W_E`, whichever is larger: at most 16 elements every 5 cycles at any `W_E`
(the study's design log). **Timing.** `n / 16` trips at II 5 (`sumsq_grp`), plus about 15.

## norm_sumsq_sh

**What.** Pass 1 with shared operators, built when `NORM_SHARE` is 8 or 16: the same 16
partial sums in the same order, `16 / NORM_SHARE` lanes a cycle. **Why.** The partials are
a recurrence: partial `i` takes its next element only when its previous add is done, six
cycles with the own adder. `norm_sumsq` has an adder and a multiplier for each of the 16
partials and uses each once in six cycles. Here the 16 partials of a word pass through two
adders (one at 16) in turn, eight trips apart, so an add has eight cycles and the loop
still takes a trip a cycle: 14 adders and 14 multipliers fewer for 256 more cycles on a
2,048-element vector (1,024 trips against 128 trips of six). The partials sit in a small
memory a lane (`pa`), which the tool is told is read again exactly `NORM_SHARE` trips after
it is written (`DK_DEPN`). **Timing.** `NORM_SHARE` cycles a word, then `NORM_SHARE` trips
to hand the partials to `norm_tree`.

## norm_tree

**What.** `S = T(p0..p7) + T(p8..p15)`, the pairwise tree of contract 6.1. `DEFECT = 1`
plants the folded-halves order the contract warns against. **Timing.** 20 cycles: four adder depths of 5.

## norm_factor

**What.** `r = rsqrt(S * f32(1/n) + f32(eps))`, `1/n` as bits; status 3 when the argument is
non-finite. **Timing.** About 130 cycles (rsqrt_own).

## norm_scale

**What.** Pass 2: `y = ftz(ftz(x r) g)` per element, `g` from the gain stream. **Timing.**
`n / W_E` cycles at II 1 (`scale_word`) plus about 10.

## norm_task

**What.** d_norm's command loop. **Timing.** Per NORM: `n / 16 * 5 + n / W_E` plus about
160 cycles.

## quant_ok

**What.** QUANT with site at most 4 and `n` a multiple of 64 in `[64, N_MAX]`. **Timing.**
Combinational.

## quant_load

**What.** Pass 1: the site's stream into `buf`, and the range with zero (C17) as the
smallest and largest monotonic key, both starting at `+0`. **Why.** Min and max are exact,
so keys give the emulator's `lo` and `hi`; the sign of a zero `lo` or `hi` never changes a
code, `z` or `s` (the study's design log). **Timing.** `n / W_E` cycles at II 1 (`load_word`).

## quant_params

**What.** `rg = hi - lo`; zero range: `inv = z = s = 0`; else `inv = f32(2^b - 1) recip(rg)`,
`z = clamp(rne(-lo inv))`, `s = rg f32(1/(2^b - 1))`; status 3 when `rg`, `inv` or `-lo inv`
is non-finite. **Timing.** About 40 cycles (recip_own).

## quant_head

**What.** The S8 header word. Golden: `dkv_pack.xq_words`. **Timing.** Combinational.

## quant_codes

**What.** Pass 2: `code = clamp(rne(ftz(x inv)) + z)`, `W_E` codes a trip shifted into a
256-bit word written every `32 / W_E` trips, to `xq` and with PROBE to `pr_tap`. **Why.**
The zero point is added after rounding, as the emulator's _act. **Timing.** `n / W_E`
cycles at II 1 (`code_chunk`) plus about 10.

## quant_task

**What.** d_quant's command loop: header, xs word, codes. **Timing.** Per QUANT: `2 n / W_E`
plus about 60 cycles.

## swiglu_ok

**What.** SWIGLU with `n` a multiple of 64. **Timing.** Combinational.

## swiglu_pair

**What.** `ftz(ftz(g sigmoid(g)) u)`. Golden: `dkv_emu.swiglu`. **Timing.** About 28 cycles: sig_eval
and two multipliers.

## swiglu_job

**What.** `2n / W_E` words of interleaved gate/up pairs (C5), `W_E / 2` outputs a word,
an output word every second input word. A word's pairs are computed `8 / SWIGLU_SHARE` a
cycle: at the default 8, one pair a cycle through one sigmoid and two multipliers.
**Why.** In the kernel a `y_gu` word arrives every 25 cycles (16 rows of the weight
stream), so eight evaluators a word a cycle sat idle 24 cycles in 25; one evaluator needs
8 cycles a word and delays nothing (measured: the frame ends 4 cycles later). The pairs go
through the same operations in the same order, so the bits are those of setting 1.
**Timing.** `SWIGLU_SHARE` cycles a word (`swiglu_word`, a trip a cycle) plus the pair's
depth.

## swiglu_task

**What.** d_swiglu's command loop. **Timing.** Per SWIGLU: `2 n / W_E` plus about 40 cycles.

## rope_ok

**What.** ROPE with rows a positive multiple of `(G_Q + 2) HEAD_DIM`. **Timing.**
Combinational.

## rope_table

**What.** The position's table row: cos then sin, `HEAD_DIM / W_E` words. **Timing.**
`HEAD_DIM / W_E` cycles.

## rope_elem

**What.** One rotated element: `lo' = x_lo cos - x_hi sin`, `hi' = x_lo sin + x_hi cos`,
pairs `(c, c + HEAD_DIM / 2)` (C6). `DEFECT = 4` plants the pair order swapped.
**Timing.** About 9 cycles: a multiplier and an adder.

## rope_job

**What.** Word `t` in, word `t - HEAD_DIM / W_E` out, from a double buffer of two heads:
a head is rotated once all its words are in; the value head of each group passes
unchanged (and is not tested for status 3: it is not an op's result). An output word's
lanes are computed `W_E / ROPE_SHARE` a cycle: at the default 8, two lanes a cycle through
two rotators (two multipliers and an adder each) instead of sixteen. **Why.** `y_qkv`
arrives a word every 25 cycles in the kernel, so a word may take 8 cycles (16 at
`ROPE_SHARE` 16) without holding anything up; the frame ends 35 cycles later (75 at 16).
The input word is still stored whole on its first trip, and each lane is the same
`rope_elem`. **Timing.** `ROPE_SHARE (rows + HEAD_DIM) / W_E` cycles (`rope_word`, a trip a
cycle) plus the depth.

## rope_task

**What.** d_rope's command loop. **Timing.** Per ROPE: `(rows + 2 HEAD_DIM) / W_E` plus
about 20 cycles.

## rscale_ok

**What.** SCALE with dest at most 3 and 1 to `2^24` rows. **Timing.** Combinational.

## rscale_row

**What.** `y = ftz(f32(acc) ftz(ldexp(s_x, -e)))`. Golden: `dkv_emu.row_scale`. **Why.** No
product here can fall just below `2^-126` (`|acc| >= 1`, `t` zero or normal), so R4 does
not reach it. **Timing.** About 6 cycles:
i2f_own and ldexp_own side by side, then a multiplier.

## rscale_job

**What.** One xs word, then one acc word a row into lane `r % W_E` of the destination's
stream, the last word padded with `+0.0`. **Timing.** `rows` cycles at II 1
(`rscale_rowloop`).

## rscale_task

**What.** d_rscale's command loop. **Timing.** Per SCALE: `rows` plus about 20 cycles.

## state_ok

**What.** LOAD, EMIT or ADD with `n` a multiple of 16 in `[16, D_MAX]`. **Timing.**
Combinational.

## state_load

**What.** `emb_h` into the state. **Timing.** `n / W_E` cycles (`load_h`).

## state_emit

**What.** The state to `h` (and `pr_h` with PROBE). **Timing.** `n / W_E` cycles (`emit_h`).

## state_add

**What.** The residual add `h = ftz(h + y)`. Golden: `dk_elem.add`. `W_E / STATE_SHARE`
lanes a cycle: at the default 8, two adders instead of sixteen. **Why.** `y_res` arrives a
word every 25 cycles; LOAD and EMIT have no arithmetic and stay a word a cycle. Each
element is read and written in one trip of one command, which the tool is told
(`DK_INDEP`), since it cannot see it through the lane index. **Timing.** `STATE_SHARE n /
W_E` cycles (`add_h`, a trip a cycle) plus the adder depth.

## state_task

**What.** d_state's command loop. **Timing.** Per command: `n / W_E` plus about 15 cycles.

## argmax_ok

**What.** ARGMAX with 2 to `2^24` logits. **Timing.** Combinational.

## am_better

**What.** A larger key, or an equal key and a lower id (C30). **Timing.** Combinational.

## am_insert

**What.** One candidate into a best-two list. **Timing.** Combinational.

## argmax_scan

**What.** Each lane keeps its best two (its ids rise, so a strict compare keeps the lower id
on ties), then the lanes are merged one lane a trip (`am_merge`); padding lanes past `n`
ignored; status 3 on a NaN, ORed over a word's lanes before the one carried OR (a
conditional OR a lane chained 16 lanes into the carried flag: csynth estimated 8.1 ns at
`W_E = 16`). **Timing.** `ceil(n / W_E)` cycles at II 1 (`scan_word`) plus about
`2 (W_E - 1)` for the merge.

## argmax_task

**What.** d_argmax's command loop: the S32 word to `pr_tok`, the token as the done token's
value (C16). **Timing.** Per ARGMAX: `ceil(n / W_E)` plus about `2 W_E` cycles.

## quant_stubs

**What.** d_quant's stubs (kernel contract 3.2, Stubs): on `xq` a header word with `n = 0`
and *last* (its `a4` and `site` the command's: `lin4` answers it with 8), on `xs` the word
with bit 63 set and every other bit 0, the `xq` stub on `pr_tap` with PROBE. A QUANT whose
site names no input stream (above 4) still names these outputs, so it writes them.
**Timing.** Three writes, one cycle each.

## had_ok

**What.** d_had accepts HAD with `n` a power of two in `[2 W_E, HAD_NMAX]` (the kernel's
lengths: 128 toy-B, 1,024 toy-D, 8,192 l1b). **Timing.** Combinational.

## had_inc

**What.** The stages whose step is below a chunk's `HAD_LC = W_E / HAD_SHARE` lanes, step 1,
2, ... `HAD_LC / 2` in that order: lane `q` with bit `S` clear gives `ftz(x[q] + x[q + S])`,
lane `q + S` gives `ftz(x[q] - x[q + S])` (the adder with the sign flipped: IEEE `a - b`).
**Why.** Inside a chunk the pairs are lanes of the same chunk, so these stages are a fixed
network of adders the chunk passes through as it arrives: four stages of 16 at `HAD_SHARE`
1, three of 8 at 2, two of 4 at 4. The stages a narrower chunk no longer holds are streaming
ones (`had_x1`, `had_sdf`), with the same pairs. **Timing.** `HAD_LOG_C` adder depths, a
chunk a cycle.

## had_in

**What.** The input side of one HAD: `mq` to its *last*, each of the count's words on to
the stages as `HAD_SHARE` chunks of `HAD_LC` lanes, low lanes first (zeros for the words an
early *last* leaves out, so every process downstream sees exactly `nw HAD_SHARE` chunks and
ends), and the frame's verdict on a one-word stream to `had_out`: false for an early or a
late *last* and for a last word that is the stub word. **Why.** The chunk is what one cycle
of the transform handles: at `HAD_SHARE` above 1 a word takes that many cycles, which the
input can afford (a word arrives about every 51 cycles in the kernel). **Timing.** One
cycle a chunk (`had_iw`).

## had_chunkp

**What.** `had_inc` on every chunk of the stream. **Timing.** One cycle a chunk (`had_ww`)
plus `HAD_LOG_C` adder depths.

## had_lanes

**What.** One adder a lane on two chunks, `ftz(a + b)` or, with `sub`, `ftz(a - b)` (the
adder with `b`'s sign flipped: IEEE subtraction). **Timing.** An adder depth in cycles.

## had_x1

**What.** The stage of step one chunk: `a` and `b` of each chunk pair in two registers, `a +
b` out when `b` arrives, `a - b` one chunk later. **Why.** Its chunks are read back one trip
after they are written, closer than a memory's read latency allows; registers do it.
**Timing.** One cycle of delay plus an adder depth, a chunk a cycle (`had_x1t`).

## had_sdf

**What.** One streaming stage of step `S` chunks (a delay-feedback butterfly), `S` from 2
to half the longest vector's chunks (256 at `HAD_SHARE` 1, 512 at 2, 1,024 at 4), a
template instance a step. In each block of `2S` chunks the first half (`a`) is written to
`A` while the stage puts out the previous block's differences `ftz(A - B)`; the second half
(`b`) is written to `B` while it puts out the sums `ftz(A + b)`. The output is the stage's
transform in order, `S` chunks late. **Why.** One adder a lane does the stage, its sum and
its difference at different times, because the difference leaves half a block later; the
price is the second memory `B` (the `b` half kept for the difference), where the textbook
form keeps `a - b` and needs a subtractor beside the adder. Each cycle the stage reads `A`,
reads `B` in a first half, and writes one of them: one read and one write a memory a cycle
(a chunk written is read again `S >= 2` trips later, which `DK_DEP2` tells the tool). A
stage whose step is not below half the vector passes its chunks on. Whatever `HAD_SHARE`,
the 13 stages of an 8,192-point transform have one adder a lane each: `13 HAD_LC` adders
(208, 104, 52) and the same bits of delay memory. **Timing.** `S` chunks of delay plus an
adder depth (`had_sdf_t`).

## had_norm

**What.** `ftz(y * c)` per lane of a chunk, `c` the kernel's `had_inv(n)` (`HAD_NORM_TAB`,
generated from `dkv_had.had_inv`); the non-finite test of the whole transform (a non-finite
sum in any stage reaches some output). **Timing.** The multiplier's depth in cycles, a
chunk a cycle.

## had_out

**What.** The output side: each chunk times the normalisation (`had_norm`), `HAD_SHARE`
chunks shifted into a word of `mh`, *last* on the final one; after a non-finite product the
final word is the stub word (3); with the verdict false the chunks are dropped and the
one-word stub is written (8). **Timing.** One cycle a chunk (`had_ow`) plus the
multiplier's depth: a word of `mh` every `HAD_SHARE` cycles.

## had_stream

**What.** One HAD in one pass, as processes joined by streams (a dataflow region):
`had_in`, `had_chunkp`, `had_x1`, `had_sdf` for steps 2 to `HCHUNKS / 2` chunks, `had_out`;
the channels are FIFOs four chunks deep (`HAD_CH`). **Why.** The steps' delays add to one
chunk less than the vector, so the first output leaves with the last input. Every output
depends on every input, so no output exists before the last input word: a frame costs its
input time, whatever that is, and then one pass of output, `n / HAD_LC` cycles. That tail
is the whole cost of sharing adders: the transform itself keeps up with any input slower
than a word per `HAD_SHARE` cycles. A channel two deep was not enough: the flow's LUTRAM
FIFO shows a word a cycle after it is written, and two chunks then pass in three cycles
(the study's design log). **Timing.** After the last input word: the processes' depths (about 110 to
150 cycles) plus `n / HAD_LC` cycles; measured in the study's design log.

## had_task

**What.** d_had's command loop: HAD runs `had_stream` (`DEFECT = 5` runs its stages in
reverse, the negative control: the same matrix, other roundings); a stub input gives the
one-word stub `mh` (8). **Timing.** Per HAD: the input's time, then `n / HAD_LC` cycles
plus the pipeline depth and a few.

## hq_ws

**What.** The bits of the values after stage `s` (step `2^s`): `HQ_W` for the input, one
more a stage, one fewer back where `HQ_SHIFT` floors that stage. With full growth
(`HQ_SHIFT = 0`) the output of the 8,192-point transform is `HQ_W + 13` bits wide.
**Timing.** 0 cycles (compile time).

## hq_lg

**What.** `log2` of a power of two at compile time: the stage index of a streaming stage
from its step in chunks. **Timing.** 0 cycles (compile time).

## hq_max

**What.** The larger of two compile-time widths (the converter's 26-bit floor). **Timing.** 0 cycles (compile time).

## hq_ok

**What.** d_hadq accepts HADQ with `n` a power of two in `[64, HAD_NMAX]` (an S8 frame a
multiple of 64 codes), d_hadqf in `[2 W_E, HAD_NMAX]` (d_had's range: the drop-in).
**Timing.** Combinational.

## hq_fix

**What.** One float lane to an `HQ_W`-bit integer: the significand shifted by `k = e - 150 +
F`, right shifts rounding half away from zero on the magnitude, then clamped to the
two's-complement range with a saturation flag. **Why.** Half away from zero needs only the
last bit shifted out (no sticky OR over a variable number of bits); a tie is an input whose
dropped bits are exactly one half, rare at the scales calibrated. **Timing.**
Combinational: a barrel shifter, an incrementer and a compare a lane.

## hq_lane

**What.** Lane `l` of a chunk as a signed value of the chunk's lane width. **Timing.** 0 cycles (wiring).

## hq_lanes

**What.** One add/subtract a lane (b inverted and a carry in when subtracting: one carry
chain), floored by one bit where the stage's `HQ_SHIFT` bit is set; with `pass`, the input
sign-extended (a stage the command's length does not reach). **Why.** As d_had's
`had_lanes`: the streaming stages put out sums and differences on alternate halves, so one
adder a lane serves both. **Timing.** 0 cycles: one adder (a `hq_ws(s)`-bit carry chain) inside its stage's cycle.

## hq_inc

**What.** The stages inside a chunk (step 1 .. `HQ_LC / 2` lanes) as a fixed network of
integer adders, the values held at `HQ_W + HQ_LOG_C` bits. **Timing.** `HQ_LOG_C` adder
depths, a chunk a cycle.

## hq_chunkp

**What.** `hq_inc` on every chunk. **Timing.** One cycle a chunk (`hq_ww`).

## hq_x1

**What.** The streaming stage of step one chunk, d_had's `had_x1` on integers: `a` and `b`
in registers, the sum out when `b` arrives, the difference a chunk later. **Timing.** One
cycle a chunk (`hq_x1t`), one chunk of delay.

## hq_sdf

**What.** The streaming stage of step `S` chunks, d_had's `had_sdf` on integers: the first
half of each `2 S` block waits in `A` while the previous block's differences leave, the
second half goes to `B` while the sums leave. `A` and `B` hold `S` chunks at the stage's
input width, so the memory of the transform shrinks from d_had's 32 bits a lane to
`hq_ws(s - 1)`. **Why.** Same schedule and order as d_had: the first output leaves as the
last input arrives. **Timing.** One cycle a chunk (`hq_sdf_t`), `S` chunks of delay.

## hq_flags

**What.** The frame's verdict word from the input side to the output side: good framing, a
non-finite input, a saturated input, and `F`. **Timing.** 0 cycles (wiring).

## hq_conv

**What.** `hq_fix` on the `HQ_LC` lanes of a chunk, with the non-finite and saturation
flags of the chunk. **Timing.** Combinational, `HQ_LC` converters.

## hq_load

**What.** Block scale only: the frame's words kept in a store (bank `j` holds chunk `j` of
each word) while the largest biased exponent is found. **Why.** The block exponent is a
property of the whole frame, so no lane can be converted before the frame's last word: this
store (`HAD_NMAX` floats, 256 Kbit) is what the block scale costs over the static one, and
the transform then starts after the frame instead of with it. **Timing.** One cycle a word
(`hq_lw`).

## hq_in

**What.** The input side. Static scale: `mq` to its *last*, each word on as `HQ_SHARE`
converted chunks with `F` from the command, the verdict after the last chunk (d_had's
`had_in`). Block scale: `hq_load`, then `F = HQ_W + 125 - e_max`, the stored frame out as
converted chunks, the verdict. **Timing.** Static: one cycle a chunk as the words arrive
(`hq_iw`). Block: `n / W_E` cycles of load, then `n / HQ_LC` cycles of output.

## hq_shifts

**What.** How many of an `n`-point transform's stages floor (`popcount(HQ_SHIFT & (n -
1))`), added to `F` to give the output's fraction bits `Fq`. **Timing.** Combinational.

## hq_i2fs

**What.** An integer times `2^-Fq` as binary32: normalised by a leading-zero count, rounded
to 24 bits to nearest even, the exponent lowered by `Fq`, flushed below `2^-126`, infinite
(status 3) above the range. **Timing.** Combinational.

## hq_qload

**What.** The fused output's first pass: the transform's chunks into a store of `HAD_NMAX`
integers of `HQ_WY` bits (chunk `t` in bank `t mod HQ_SHARE`, so a row of the banks is a
word of `W_E` lanes) and their range with zero. **Why.** The quantiser's range needs every
output before the first code: this is the store d_quant holds today (there as 8,192 floats);
it is the only frame store of the static scale. **Timing.** One cycle a chunk (`hq_yl`).

## hq_qparams

**What.** From `R = hi - lo`: `K = bitlength(R) + HQ_MQ`, the reciprocal `M =
floor(q 2^K / R + 1/2)` by a restoring division of the normalised `R`, the zero point and
the per-token scale `s = fmul(fmul(i2f(R 2^-Fq), had_inv(n)), f32(1/q))`. **Why.** The
input scale and the normalisation cancel in the codes (a ratio to the range); they enter
`s` only, one float multiply pair a vector. **Timing.** `HQ_MQ + 1 + HQ_WY + 1` cycles of
division (`hq_div`, 46 at `HQ_W` 24), then two multipliers (about 8 cycles).

## hq_qcodes

**What.** The second pass: per element `clamp(rnd(y M / 2^K) + z, 0, q)`, `W_E` codes a
trip, two trips an S8 word. `rnd` is half up: the product shifted by `K - 1`, its low 12
bits kept (the quotient is below 512 in magnitude), plus one, halved. **Timing.** One cycle
a row of `W_E` lanes (`hq_cw`): `n / W_E` cycles, as d_quant's code pass.

## hq_qsink

**What.** The fused output of one HADQ: `hq_qload`, the verdict, then the stubs (8, 3) or
the S8 header, the S9 word and `hq_qcodes`. **Timing.** `n / HQ_LC` cycles, the division,
`n / W_E` cycles.

## hq_fout

**What.** d_hadqf's output: per lane `fmul(hq_i2fs(y, Fq), had_inv(n))` (the own float
multiplier), `HQ_SHARE` chunks a word of `mh`, d_had's framing (`had_out`). **Why.** The
drop-in with no stream change: integer inside, float at both edges, d_quant unchanged.
**Timing.** One cycle a chunk (`hq_ow`).

## hq_stream_q

**What.** One HADQ as a dataflow region: `hq_in`, the transform's stages, `hq_qsink`.
**Timing.** Static scale: the input's time, then about `n / HQ_LC` (the transform) plus
the division plus `n / W_E` (the codes) cycles after the last word.

## hq_stream_f

**What.** One HADQ of d_hadqf as a dataflow region: `hq_in`, the stages, `hq_fout`.
**Timing.** Static scale: about `n / HQ_LC` cycles after the last word (d_had's tail).

## hq_fused

**What.** Whether a command is a QUANT of the fused site: `arg0[7:0] = 3`, `arg0[31:16] = 0`,
`arg0[15:8]` the static F. **Why.** d_hadq takes d_quant's place in the graph (a stream has
one writer, and d_quant writes xq, xs and pr_tap for every site), so every other command
must be d_quant's, bit for bit. **Timing.** 0 cycles (combinational).

## hq_quant_cmd

**What.** One command of d_quant's other sites: d_quant's `quant_task` body, its stages
(`quant_load`, `quant_params`, `quant_codes`, `quant_stubs`) unchanged. **Timing.** As
d_quant: `2 n / W_E` plus about 60 cycles a QUANT.

## hadq_task

**What.** d_hadq's command loop: d_quant with site 3 replaced (`hq_fused` commands through
`hq_stream_q`, every other one through `hq_quant_cmd`; the saturation flag in the done
token's value at status 0; done tokens as d_quant's, unit 4). **Timing.** Per command, the region's cycles plus 2.

## hadqf_task

**What.** d_hadqf's command loop (d_had's frames). **Timing.** Per command, the region's cycles plus 2.

## The wrappers: d_norm, d_quant, d_swiglu, d_rope, d_rscale, d_state, d_argmax, d_had, d_hadq, d_hadqf

`hw/wrap/<task>.sv` (copied to `hw/rtl/` for the current top, a framework limitation noted by the study) instantiates the generated top `<task>_gen_<task>` and renames its clock
(`ap_clk` to `clk`; the flow's out-of-context synthesis times the port named `clk`) and its
block control (`ap_start`, `ap_done`, `ap_idle`, `ap_ready` to `blk_start`, `blk_done`,
`blk_idle`, `blk_accept`). The reset is already active low (`config_rtl -reset_level low`
in `directives.tcl`: `ap_rst_n` to `rst_n`). Every FIFO port keeps its generated name.
Wiring only: combinational, 0 cycles. Written by a script from the generated port list
(`<scratch U2>/tools/wrappers.py`), then formatted.
