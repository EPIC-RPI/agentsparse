# Walkthrough: lin4 (one lane group of the decode kernel's linear engine)

One section per module, headed by its name (contract `hardware-style.md`, rule G4). The
formats are the decode kernel's (`decode-kernel/contract.md` sections 3.2 and 3.3,
cited "K"); the choices this study made where the kernel left the boundary open are
`contract.md` section 5.2 (U1 to U13; U4 and U10 to U13 revised after the review,
"REVISED U1R").

## Data path at a glance

A weight beat taken at the port in cycle `t - 1` sits in the port's register slice
(`l4_rslice`) in cycle `t`, where row control takes it. Then (cycle numbers are register
outputs; `LANE_PIPE = 2`):

| Cycle | Where | What |
|---|---|---|
| t | `l4_rowctl` | beat classified; activation RAM and mantissa buffer read addresses issued; a mantissa beat written; the beat's descriptor formed |
| t+1 | `l4_slice`, `asp_ram_sdp` x2, `l4_delay` (one stage) | 64 weight operands; 64 activation operands; the mantissa word; the descriptor |
| t+1 | `l4_mpick` (combinational), `l4_delay` in | the beat's two mantissas enter the 6-stage delay with the flags |
| t+2 .. t+4 | `asp_mac_lanes` (`PIPE = 2`) | operand registers, product registers, 64 products |
| t+5 .. t+7 | `asp_adder_tree` x2 (`R = 2`) | the two 32-input group sums |
| t+7 | `l4_delay` out | the mantissas and flags line up with the sums |
| t+8, t+9 | `l4_gscale` | products with the mantissas; the pair's sum, shifted in the head's high pass |
| t+10 | `l4_acc` | the row's sum (on its last beat) |
| t+11 | `l4_emit` | the row word leaves the output FIFO: 12 cycles after the port handshake |

Nothing in this path stalls: the only back-pressure point is the header beat, which
`l4_rowctl` takes only while `l4_credit` says fewer than `ROWQ` rows are between their
header and the output handshake, so the two row FIFOs in `l4_emit` cannot overflow. The
weight stream's ready is a function of registers only (row control's state, the credit's
registered `ok`, the run's registered `empty`), which is what the I/O-timed synthesis needed.

## l4_xload

**What it does.** Takes an activation frame (K §3.2 S8): from the header it keeps the
zero point `z`, the site (its low byte) and the length `n`; from each code word it forms
the 32 lane operands `code - z` (9 bits signed; a code is zero-extended, so 4-bit codes
need nothing special) and holds the first word of a pair in a 288-bit register; with the
pair's second word it writes one 576-bit RAM row (64 operands) at address `word / 2`.
After `x_last` it raises `done` for one cycle with `n / 64`, the site and `x_err`.
`x_err` is set when the magic is wrong, `n` is 0, not a multiple of 64 or above
`D_IN_MAX`, or the number of code words is not `n / 32` (U7).

**Why this shape.** The operands are formed once, at load, rather than at every row
(U8): a RAM row of 576 bits is eight 72-bit block RAMs, the same count codes of 512 bits
would take, and the 32 subtractors then run once a vector instead of 64 a beat. It only
accepts words while row control is between runs (`load_en`), which is the alternation of
U1.

**Timing.** One code word a cycle; the last pair's RAM row is written in the cycle its
second word is taken; `done` 1 cycle after `x_last`. `x_ready` is 1 from the first cycle
after reset while the group waits for a vector (a producer drives no valid in reset).

## l4_hcheck

**What it does.** For the header beat on its input, compares the magic with `0xD4C1`, the
matrix with the loaded vector's site, the head flag with `matrix == 4`, the row index with
the one expected (`cfg_port` for the run's first row, then `cfg_nports` more for each
header taken), the layer with `cfg_layer` and the proposed field `d_in` with the vector's
n (U5, U10). `hdr_err` is the OR of the six. `cfg_port`, `cfg_nports` and `cfg_layer` are
read at the run's start.

**Why this shape.** The check is what lets a misaligned or misdirected stream show as a
flagged row (the kernel's status code 2) instead of silent garbage (K §3.3, C1); the
layer and d_in comparisons close the two gaps the review found. It is combinational on the
beat so the flag can be queued with the row's metadata in the cycle the header is taken.

**Timing.** Combinational from the header word to `hdr_err`; the expected index steps 1
cycle after `hdr_take`; the configuration is taken 1 cycle after `run_start`.

## l4_credit

**What it does.** Counts rows in flight: plus one when a header is taken (`admit`), minus
one at an output handshake (`retire`); `ok` while the count is below `ROWQ`, kept in a
register computed from the next count.

**Why this shape.** The datapath after row control has no back-pressure (every library
cell's `out_ready` is tied high), so the output FIFO must have room for every row that can
be inside it. Admitting a row only with a free credit bounds rows inside the group to
`ROWQ`, the depth of both row FIFOs; that is cheaper than an elastic 11-stage pipeline.
`ok` is a register because it gates the weight stream's ready, which runs combinationally
back through the port slices.

**Timing.** The count and `ok` change 1 cycle after an event.

## l4_rowctl

**What it does.** The group's control. A state machine `LOAD`, `WAIT`, `HDR`, `MANT`, `CODE`:

- `LOAD`: waits for `l4_xload`'s `done`; the run starts there when its command (`go`) is
  already offered, else it waits in `WAIT` (REVISED K1, `run_go`: the kernel issues RUN
  after LOADX's done token, so the run's layer and count are known only at its go). The go
  handshake is `run_start`, when `l4_runctl` and `l4_hcheck` read the configuration.
  In `WAIT`, an activation word waiting at the loader (`x_wait`, with no go offered) sends
  the group back to `LOAD`: the frame is loaded and replaces the vector held, whole (a
  second LOADX before a RUN, kernel contract 2.3; before the review the group took no
  second frame and the engine hung on it). A go offered in the same cycle wins: in the
  engine the decoder never offers both, and `l4_unit` holds go high.
- `HDR`: takes a header beat when `credit_ok`; lays the row out by the header's own `d_in`
  (U10): `d_in / 64` code beats a pass, `ceil(d_in / 512)` mantissa words; keeps the head
  flag, `m_row`, and whether the row is flagged (`hdr_err` from `l4_hcheck`, or the
  vector's `x_err`: U11, its code beats then go through as zero weights). A header whose
  d_in cannot be laid out is a row of one beat. In a run that declares no rows (`empty`)
  it takes its frame's first beat (the producer's stub) as one beat of zeros (U4; REVISED
  K1: before, it took no beat and left the stub for the next run).
- `MANT`: writes each mantissa beat into the mantissa buffer at its index.
- `CODE`: for code beat `b`: activation RAM address `b` (block, the head's high pass) or
  `b - n64` (the head's low pass), mantissa word `b / 8`, slice `b mod 8`; the slicer told
  whether the nibbles are unsigned.

A row ends at its last code beat, at `w_last`, or at a header it cannot lay out; the run
ends with the row that has `w_last` or the row `l4_runctl` says is the last by count
(U4). A run that ends before `w_last` (by count, or a run of no rows) pulses `run_cut`, and
`l4_wdrain` drops the rest of its frame (REVISED K1). The descriptor of each datapath beat (first, last, end of run, `frm_err`, `cnt_err`,
shift, slice, head, `m_row`) goes out combinationally and is registered by a one-stage
`l4_delay` in `l4_lane`.

**Why this shape.** One counter serves the mantissa and code beats of a row; the beat
kinds follow from the header, so no row length travels in the stream and a vector of the
wrong length cannot shift every later row. The read addresses leave combinationally in the
cycle the beat is taken because both RAMs register their read.

**Timing.** Combinational from the state to `w_ready`, the RAM addresses and the
descriptor; one beat a cycle except at a header without credit.

## l4_slice

**What it does.** Cuts a 256-bit code beat into 64 lane weight operands of 5 bits: the
nibble sign-extended (block rows, the head's high pass), zero-extended (the head's low
pass, `lo` in `[0, 15]`), or 0 (a beat that only closes a row); registered.

**Why this shape.** One lane type serves the int4 block weights and both nibble passes of
the int8 head (K §3.3, C2); the 5th bit is what the unsigned low nibble needs.

**Timing.** 1 cycle; one beat a cycle.

## l4_mpick

**What it does.** Picks the two mantissas of a code beat's groups: bits `[32 s +: 16]` and
`[32 s + 16 +: 16]` of the row's mantissa word for slice `s` (block rows), or `m_row`
twice (head rows).

**Why this shape.** A mantissa word covers 16 groups, eight code beats; picking 32 bits
here, one cycle after the read, lets the delay line carry 32 bits instead of the whole
256-bit word.

**Timing.** Combinational.

## l4_delay

**What it does.** Carries the beat's descriptor (first, last, end, frm, shift) and its two
mantissas, 37 bits, through `SB_DLY = 6` registered stages; the valid bit of each stage is
reset, the payload is not.

**Why this shape.** The lanes (3 cycles) and the group sums (3 cycles) are fixed-latency
library cells that never stall here, so a fixed delay keeps the side information aligned
with the sums without a FIFO. A shift register of plain registers is what the tools map to
SRLs or flip-flops.

**Timing.** 6 cycles; one item a cycle.

## l4_gscale

**What it does.** Multiplies each group sum (18 bits signed) by its mantissa (16 bits,
unsigned, made a non-negative 17-bit signed value) and registers both 35-bit products;
then adds them and, in the head's high pass, shifts the sum left 4 (the high nibble weighs
16), and registers the 40-bit result. The four flags travel with it.

**Why this shape.** Two multipliers of 18 x 17 bits, one DSP block each; the add and
shift after a register, so neither DSP's output path carries the adder. Shifting after
the mantissa product is the same integer as shifting the group sum first.

**Timing.** 2 cycles; one beat a cycle.

## l4_acc

**What it does.** The row accumulator: the first beat of a row loads its value
(sign-extended to `ACC_W`), every later beat adds; on the row's last beat the sum is
presented one cycle later with `end` (the run's last row) and `frm` (U6).

**Why this shape.** `ACC_W = 48` holds every row (43 bits at the head's bound, K §3.3);
the value is exact, never rounded. The narrowed mutant (`ACC_W = 42`) wraps here.

**Timing.** 1 cycle from a row's last beat to `r_valid`.

## l4_emit

**What it does.** Queues each row's metadata (row index, `e`, matrix, pad and head flags,
`hdr_err`, `x_err`) in a FIFO when its header is taken; when the row's sum arrives, pops
it and pushes the row word (contract 3.2: S11's layout with the flags in bits 96..101,
`cnt_err` and `frm_err` coming with the sum) and its `last` into the output FIFO. `o_pop`
tells the credit that a row has left.

**Why this shape.** The metadata is known at the header, the sum 11 cycles after the row's
last beat; with rows as short as three beats, several rows are in flight, so the metadata
waits in a FIFO in row order instead of travelling down the pipeline. Both FIFOs are the
library's `asp_fifo` (`ROWQ = 8` deep, distributed RAM).

**Timing.** 1 cycle from `r_valid` to `o_valid`.

## l4_lane

**What it does.** Wires the modules above and the library cells: register slices on the
two input streams (`l4_rslice`), the activation RAM and the mantissa buffer
(`asp_ram_sdp`), the 64 lane products (`asp_mac_lanes`, `PIPE = LANE_PIPE = 2`, every beat
`first` and `last`, so each lane's output is its product), the two group sums
(`asp_adder_tree`, 32 inputs, a register every two levels).

**Why this shape.** It is the kernel's lane group, with the kernel's three streams as its
ports (K §2.2 S8, S10, S11 before the collector) and the run's configuration as static
inputs, so a kernel builder instantiates it `P` times behind a collector. `PIPE = 2` was
kept against `PIPE = 1`: the same I/O-timed WNS, 256 LUT fewer for 322 FF more and a cycle
of latency (verdict.md, Q3).

**Timing.** `1 + SB_DLY + 5` = 12 cycles from a row's last weight beat at the port to its
row word (measured by the bench `tb/l4_lane`, test `one_weight_beat_per_cycle`); one weight
beat a cycle within a run while rows of three or more beats arrive.

## l4_demux

**What it does.** In the stream harness, sends a frame's first word (the activation
header) and the next `ceil(n / 32)` words to the activation stream, `x_last` on the last
of them, and the remaining words to the weight stream with `w_last = in_last` (U2). A frame
that ends inside its activation part gives the weight stream one zero word with `w_last`
(state `ZERO`, U13), so the lane group ends the run it started with a flagged word.

**Why this shape.** The harness has one input stream; the kernel feeds the two from
different producers. Splitting on the header's count keeps both streams' framing the
kernel's; the zero word keeps the unit from waiting for weights that never come (review
S1).

**Timing.** Combinational: a word passes in the cycle it is taken; the zero word 1 cycle
after the frame's last word.

## l4_unit

**What it does.** The harness unit: `l4_rslice` on the input, `l4_demux`, then
`l4_lane`; `cfg_user` holds the run's configuration `{cfg_rows_en, cfg_rows, cfg_layer,
cfg_nports, cfg_port}`.

**Why this shape.** The stream harness's port list, so the harness wrapper, its counters
and its baseline run the group unchanged; the input register keeps the demux's word-count
adder off the port.

**Timing.** 13 cycles from a row's last weight beat to its `out_valid`; the first weight
beat can be taken by row control 2 cycles after the activation frame's last word.

## l4_rslice

**What it does.** A one-word register slice on a framed stream: a word and its `last` are
registered, and the next word is taken in the cycle the held one leaves, so one word a
cycle passes. `in_ready` is held low during reset and in the first cycle after it.

**Why this shape.** The lane group's ports are registered (a review): without the
slices an input port drove the header-count adder of the demux and the `code - z`
subtractors straight into the block RAMs. The library's `stream_register` does the same
job but holds `ready_o` high while in reset (its valid register is 0), so a word offered
in reset would be taken and then lost, and it resets asynchronously from a bridged
`rst_ni`; this slice resets synchronously and keeps ready low until reset is over.

**Timing.** 1 cycle from an input handshake to `out_valid`; one word a cycle; `in_ready`
is combinational from `out_ready`.

## l4_runctl

**What it does.** Run bookkeeping (U4): at a run's start it keeps the declared row count
(`cfg_rows`, `cfg_rows_en`); it counts rows as they end; `last_row` says the row in
progress is the run's last by count, `empty` that the run declares no row.

**Why this shape.** A run must end even when its stream lacks `w_last` (the kernel would
otherwise hang); row control ends it at `w_last` or at `last_row`, whichever comes first,
and flags a disagreement (`cnt_err`). Kept apart from row control so that the count is one
small piece a reader can check. A run that ends by count still reads its whole frame
(`l4_wdrain`, REVISED K1).

**Timing.** Outputs are registers or compares of registers: 1 cycle after `run_start` or
`row_done`.

## l4_wdrain

**What it does.** Makes every run read exactly one weight frame, to its `w_last`, as the
kernel contract's 3.9 requires of every unit (REVISED K1). While passing, it is a wire
between the port slice and `l4_rowctl`. When row control pulses `cut` (its run ended
before `w_last` with the beat it took in that cycle: by its declared count, or a run of no
rows on its frame's first beat), it takes and drops the frame's remaining beats, holding `d_valid` low, until the
beat with `last`; the next frame then reaches row control whole.

**Why this shape.** Before K1 a run that ended by count left the rest of its frame for the
next run, which then read another run's rows (the kernel's producer writes one frame per
command, so the stream would lose its framing), and a run of no rows took no beat at all.
Dropping the rest is one job with one state bit, so it sits in front of row control rather
than as a fifth state of row control's machine; row control only says when its run ended
early. `cut` always comes with a handshake (a run of no rows takes one beat for it), so
no beat already offered to row control is withdrawn (the stream rule on `down`).

**Timing.** 0 cycles while passing (`u_ready` is `d_ready`, combinational); from the cycle
after `cut`, one beat dropped per cycle the producer offers one, `u_ready` high.


## l4_cmerge

**What it does.** The collector's merge. For one run it reads the `NP` lane frames in row
order (port `k`'s `i`-th row is row `k + i NP`, contract 3.6): round robin over the ports,
a port that has given its `last` skipped. It marks the run's final word (`m_fin`). A run
starts only when its descriptor and every port's first word are there; from them it
decides whether the run is a stub: the descriptor's VOID flag or refusal code, or a first
word that says its input was a stub (`x_err`, or `last` with `hdr_err`: a one-word weight
frame).

**Why this shape.** Waiting for every port's first word costs nothing (the lane groups
start their runs together) and lets the stub decision be made before the first S11 word,
which the kernel's refusal rule requires (one stub word, not a partial frame; the kernel
study's dk_graph, rule 1). Skipping ended ports keeps a short frame on one port from
stalling the others; with equal frames no port is skipped before the last sweep.

**Timing.** 0 cycles from a lane word to `m_valid`; one word a cycle; an ended port costs
one cycle of skip.

## l4_cout

**What it does.** Forms S11 from the merged words: padding rows dropped, the flag bits
`[101:96]` stripped (S11's `[127:96]` is 0), one real row held back so that `last` goes on
the final real row. A stub run's words are all dropped and one zero word with `last` is
written, marked: bit 127 set. A run in which a row was flagged after rows had been written
(status 2) keeps its length, and its last word carries the same mark (kernel contract 3.9,
point 9): the consumer d_rscale reads bit 127 on the frame's last row and treats the
whole frame as a stub, so nothing computed from it is appended to the key/value store.
Then the run's done word: status (0 when void, else the decoder's code, else 8 for
a stub input or a run with no real row, else 2 if any word carried a flag) and the real
rows written.

**Why this shape.** Padding rows are the last rows of the stripes, so the final real row is
known only when the next word is padding or the run ends: one held row is the whole cost.
The status follows the kernel's precedence (7, 8, 2) and is raised after the first output
by a later flag without shortening the frame (dk_graph rule 2). The held row is what
makes the mark possible: the flag of every row, padding rows included, is known before
the last real row leaves.

**Timing.** A real row leaves when the next real row (or the run's end) arrives; one word a
cycle; one cycle for the final word and one for the done word.

## l4_coll

**What it does.** The linear engine's row collector (kernel contract 1.2): a two-word
`asp_fifo` on each of the `NP` lane inputs and on the run descriptor, `l4_cmerge` and `l4_cout`. One
descriptor a RUN, from the engine's command decoder.

**Why this shape.** The contract asks for registered inputs: the merge's `NP`-way select is
the other term that decides the clock, so every lane word starts it from a register. The
output goes through a two-word `asp_fifo`, whose `push_ready` is a register: with the ports
timed, the consumer's ready otherwise reached the lanes' readies in one cycle and missed
300 MHz (records `98a99d`, `0852d0`); the input FIFOs' `push_ready` is a register too, as
the merge's `NP`-way select into a register slice's ready missed it at NP = 24, and so
did the descriptor's ready, which carried the merge's `NP`-input AND of first words. The done
word waits until the output FIFO is empty, so a token follows every word of its run.

**Timing.** 2 cycles plus one held row from a lane word to its S11 word; one S11 word a
cycle (`tb/l4_coll`, `one_row_word_per_cycle`).

## l4_lin

**What it does.** The linear engine without its command decoder (kernel contract 1.2,
`lin4` = `P` lane groups and a row collector): the activation stream broadcast by the
library's `stream_fork` (PULP common_cells, vendored) to `NP` lane groups (group `k` on weight stream `k`, `cfg_port = k`,
`cfg_nports = NP`), each RUN's descriptor broadcast by a second `stream_fork` to every group's
`go` and to the collector, and `l4_coll` merging the groups' rows into S11.

**Why this shape.** `stream_fork` is the known-good cell for one stream to several (it
keeps the per-output taken bit, so no group is offered a word twice); its asynchronous
reset comes from `asp_rst_bridge`. One descriptor per RUN does both jobs the command decoder will have: it
starts every group's run (its configuration is read at that go) and tells the collector
whether the run is void or refused. The decoder (S1 commands to descriptors, LOADX and END
tokens) is the next block; this top is what it will drive. Each group's vector passes a
two-word FIFO after the fork: the FIFO's ready is a register, so the broadcast's ready is
a join of `NP` registers instead of every group's loader state, the engine's widest
combinational path before (a review); a vector reaches its group one cycle later.

**Timing.** As `l4_lane` and then `l4_coll`; one S11 word a cycle at most, the lane groups
writing one row each every row's beats.

## l4_xgate

**What it does.** The gate on the activation stream between d_quant and the lane groups.
While the decoder's `pass` is high it hands the stream's words on; while `stub` is high it
offers one stub word instead (an S8 header with `n = 0` and `last`); otherwise nothing is
offered and nothing is taken. `w_take` pulses for every word of a passing frame and `f_end`
when a frame's last word (or the stub word) is handed on.

**Why this shape.** A LOADX reads exactly one frame whatever its status (kernel contract
3.9, rule 1), and the frames of later commands may already wait on the stream, so the
stream is closed between commands. A RUN with no vector held must still make every lane
group read its weight frame; the groups read weights only after a vector, so the gate
gives them a vector that every group flags. It was part of `l4_cmd` and is its own module
since the review (one job a module).

**Timing.** Combinational: a word passes in the cycle it is offered and taken.

## l4_xchk

**What it does.** Decides whether the frame a LOADX passes is the vector its command
names. It reads the header (magic, `n`, the site's high byte, `n` against the command's
arg0), counts the code words, and at the frame's last word says `bad` when the frame is a
stub (one word, or `n = 0`), malformed by the same rule `l4_xload` uses in every lane group
(`n` a positive multiple of 64 at most `D_IN_MAX`, `n / 32` code words, a site that fits 8
bits), or of another length than the command's.

**Why this shape.** The kernel's rule (3.9, rules 1 and 2; dk_graph) is that the unit
which reads a bad frame reports it at that command: status 8 on the LOADX. Before the
review the decoder knew only stubs, so a frame one word short answered 0 at its LOADX and
8 at the RUN, which in the kernel's schedule can be a phase later and names the wrong
command. The lane groups keep their own check (`x_err`): they must not compute with a bad
vector whoever sent it. The bench compares the two rules on the same frames through one
golden (`l4.parse_x`).

**Timing.** `bad` is combinational from the frame's last word and the registered header
verdict; the decoder reads it in that cycle.

## l4_calls

**What it does.** Keeps the two values of the END token: how many tokens the engine has
sent since the previous END (the call's commands; END itself is not counted) and the first
nonzero status among them. The END token's handshake clears both.

**Why this shape.** The engine is a detached task: it is started once and never reset
between kernel calls. A counter cleared only by reset answered the second call with twice
the first call's count (a review), which the sequencer compares with its own per-call
count. A call ends at its END, so that is where the counters start again (kernel contract
2.3). The first status is what contract 3.2 asks of every END token.

**Timing.** Registered: a token's handshake shows in `count` and `first` one cycle later;
the decoder takes the next command at the earliest in that cycle.

## l4_cmd

**What it does.** The engine's command decoder (kernel contract 2.3, 3.2 S1 and S2, 3.9),
one command at a time, one token a command. LOADX opens `l4_xgate` for exactly one
activation frame and answers when its `last` is taken: 0 when void, 7 when arg0 is not a
length lin4 takes, 8 when `l4_xchk` says the frame is not that vector. RUN puts the
command's layer and arg1 on the groups' configuration, offers the run's descriptor (void
flag; code 7 for an arg1 of 0 or wider than `ROWS_W`, 8 when no valid vector is held) and
answers with the collector's status and real rows. A RUN with no vector held first sends
the groups one stub vector word, so that they read their weight frames and the call
cannot hang. END answers one token with `l4_calls`' count and first status; an opcode lin4
does not have answers 7 and moves nothing.

**Why this shape.** The kernel issues LOADX and RUN as separate commands, a phase barrier
apart for OPROJ and DOWN; holding the vector's state here (held and valid; invalid after
reset, after a void or refused LOADX and after each RUN) gives the state rule of the
kernel's 3.9 (a command that reads invalid state answers 8). A second LOADX before a RUN
replaces the vector: the gate passes its frame and every lane group loads it again
(`l4_rowctl`'s reload). END changes no vector state. One command at a time keeps every
token in command order.

**Timing.** One cycle per state step; a token one cycle after its command ends.

## l4_eng

**What it does.** The linear engine as the kernel instantiates it: `l4_cmd` and `l4_lin`.
Commands in, tokens out, the activation stream, `NP` weight streams and S11; no scalars,
every stream framed by `last`, nothing held between commands, so it can run as a detached
TAPA task (`asp export rtl l4_eng --wrap tapa --task lin4 --detached --stream w=wb`: the
weight bundle becomes `NP` FIFOs).

**Why this shape.** The decoder is the only place the command stream's fields meet the
engine, so the lane groups and the collector stay as tested on their own. The activation
input passes a two-word FIFO: the broadcast's ready depends on its valid
(`stream_fork`), which with the ports timed missed 300 MHz (record `d478d2`), and a
register slice still carried that ready, a join over every lane group, to the port; the
FIFO's ready is a register.

**Timing.** As `l4_cmd` and `l4_lin`: a RUN's first S11 word about 1 + 3 + SB_DLY + 5
cycles after its rows' first weight beats, then one S11 word a cycle at most; a token one
cycle after its command ends.


## l4_tdec

**What it does.** The command decoder as a task of its own, for the engine split into
tasks: `l4_cmd` with its two outputs to the engine (the activation words it passes and
each RUN's descriptor with the run's layer and rows) merged into one tagged stream `q`,
and the collector's done word taken as one packed word. A word with bit `BEAT_W` set is a
run word (`[0]` void, then code, layer, rows); any other is an activation word.

**Why this shape.** Between tasks every stream is a FIFO of its own, and the tool that
places the tasks may add registers to any of them, so two streams from the decoder would
reach a lane group in no fixed order: a run's go could pass the last words of its vector,
or a second vector arrive after the go it was sent before. One stream keeps the decoder's
order by construction. The decoder never offers an activation word and a run at once (its
states `LOAD` and `XSTUB` against `ISSUE`), so the merge is a mux with no state.

**Timing.** As `l4_cmd`, with the activation input through a two-word FIFO (one cycle;
`x_ready` a register): the merge is combinational, and without the FIFO an activation
word would go from the `x` port to the `q` port in one cycle, which with the ports timed
cannot meet 300 MHz.

## l4_tfork

**What it does.** The broadcast as a task: each word of the tagged stream goes to every
lane group once (the library's `stream_fork`, which holds the word until each output has
taken it), a run word with the group's own port index written into it; each run word's
void flag and code also go to the collector, which takes no other word.

**Why this shape.** A lane group as a task has no configuration input: its port index
comes with the run word, so one module serves every group. The collector needs only the
run's descriptor. The lanes' outputs are a bundle of `NP` streams whose word is repeated
per element (a bundle shares no port).

**Timing.** The tagged stream enters through a two-word FIFO (one cycle; `q_ready` a
register, where the fork's own ready is a join over every output's ready); a word leaves
the FIFO when the last output has taken it.

## l4_tlane

**What it does.** One lane group as a task: `l4_lane` behind the tagged stream. An
activation word goes to the group's `x` port; a run word is the group's go (`go_valid`), and its
fields are the run's configuration (port, layer, rows), read at that handshake.

**Why this shape.** The lane group itself is unchanged: it takes an activation word that
waits before any go (`l4_rowctl`), so the stream's order is the order it acts in, whatever
the FIFO before it holds.

**Timing.** As `l4_lane`, with the tagged stream through a two-word FIFO (one cycle;
`lx_ready` a register): the word's tag chooses between the group's two readies, which
would otherwise be a path from an input port to an output port.

## l4_owed

**What it does.** A small up/down counter with one output, `some`: up at a grant, down at
its end, `some` high while the count is not zero. The split engine's tasks use it for two
things: runs passed on whose answer has not left (a lane group's last row, the collector's
done word), which holds the end-of-call word back; and frames allowed in on a second input
(a weight frame per go, a lane frame per run, an activation frame per LOADX), which keeps
a task from reading the next call's words before its start.

**Why this shape.** Each task has a FIFO or a register at its inputs that takes a word as
soon as one is offered. With two calls' inputs waiting, that read the first words of the
next call before `done` (the stall harness reports it as calls crossed). A frame is let in
only when the command that needs it has been taken, so a call moves exactly its own words.

**Timing.** Registered: an event shows in `some` one cycle later; `RUNQ_W` bits.

## l4_tcoll

**What it does.** The row collector as a task: `l4_coll` behind the broadcast's words. A
run's descriptor goes to the collector; an end-of-call word (`r_end`) is held until every
run passed on before it has answered its done word, then taken, and `done` pulses.

**Why this shape.** A task placed outside the kernel's control region must be a called
task: it starts at `start` and says `done` once per kernel call. The call's end comes in
band, as the word the decoder sends for an END, so no task needs a count of the call's
runs. The collector answers a run only after its S11 frame has left (`l4_coll`), so "every
done word taken" also means every output word of the call has been written. `l4_tdec`,
`l4_tfork` and `l4_tlane` end their calls the same way: the decoder when its END's token
and end-of-call word have left, the broadcast when every output has taken that word, a
lane group when the last row of every run before it has left. State is kept across calls
(nothing is reset at `done`); between `done` and the next `start` a task takes no word.

**Timing.** As `l4_coll`, with the broadcast's words through a two-word FIFO (one cycle;
`r_ready` a register); `done` the cycle after the end-of-call word is taken.

## l4_split

**What it does.** The engine as its tasks joined the way a TAPA graph joins them: the
decoder, the broadcast, `NP` lane groups and the collector, with a two-word FIFO on every
stream between two tasks (the tagged stream twice, each lane's rows, the run descriptor,
the done word). It has `l4_eng`'s ports and is run by `l4_eng`'s bench: the same commands,
frames, gaps and stalls must give the same S11 words and tokens.

**Why this shape.** `l4_eng` at 24 lane groups is one task of about 120 thousand LUTs,
which the floorplanning recipe can place but not divide. As separate tasks each lane
group can sit where its weight port's memory is, and the streams between them can be
registered. This top exists to show the split form equal to the joined one before either
goes into the kernel; in the kernel the tasks are exported one by one and TAPA supplies
the FIFOs.

**Timing.** One cycle more per FIFO than `l4_eng`, each task's input FIFO and the FIFO
between two tasks counted: five from a command's word to a lane group, one from a lane
group to the collector, two for the run descriptor and one for the done word, per
command; the rate inside a run is unchanged (one weight beat a cycle a lane,
one S11 word a cycle).
