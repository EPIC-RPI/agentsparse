# Walkthrough: dk_seq, the decode kernel's sequencer

`dk_seq` is the task that drives every other unit of the decode kernel (kernel contract,
`decode-kernel/contract.md`, sections 2.1, 2.3, 3.2, 3.9). It is control only: no
arithmetic on data, one loop nest. What it writes is fixed by one table,
`model/seq_table.py`, rendered into `hw/seq/gen/seq_table.h`; the C++ below is generic over
that table, so a new op of an existing unit is one table row, and a new unit one row of
the unit list (it adds one command port and one done port).

How a call runs: check the eight scalars; check every count the call will issue; then for
each step, for each phase of the step (EMBED, four phases per layer, HEAD: 4 L + 2
barriers), write the phase's commands and take their done tokens; then END to every unit
and the stat words. A refusal (a nonzero status in a done token) is recorded and the call
runs to its end (section "seq_task"): every count-terminated task of the kernel then ends.

Ports: 8 scalar inputs (`ap_none`); the **command bus** (136 bits: a 128-bit S1 word and
its command port, one of 17 at `l1b` with `d_had`), spread to the units by the glue task
`cmd_demux` (and to `w_rd`'s and `kv_app`'s instances by `cmd_fan`); the **done bus** (a
128-bit S2 token and its done port, one of 18), gathered by `done_merge` from every unit
(`kv_app`, `attn_rmux`, `kv_mem` through `done_mrg`); one stat stream (128 bits: value,
word index, last) to the `st_wr` memory task. Three FIFOs in all. A first form with one
stream per port (arrays of 17 and 18 streams) passed C simulation and was scheduled, but
Vitis HLS 2023.2 crashed generating its RTL in five variants (the study's design log); the bus form
also keeps `dk_seq` independent of the port count.

## seq_scalars_ok

The scalar rules of contract 2.1 in one expression: `n_steps` in [1, 65,535] and at most
512 with probes on, `pos0 + n_steps` within the rotary table (`MAX_POS`), `tok0` below
`VOCAB` unless forced, mode bits 31:3 zero, probe level at most 2, `attn_frames` equal to
`n_steps L N_KV / E` and `attn_dense` equal to `1 - mode.SPARSE`. False is status 1, found
before any command. Combinational. Golden `model/dk_seq.py::check_scalars`.

## seq_arg

Evaluates one argument of a table row. Six kinds, the only arithmetic the sequencer does:
a constant; `v + layer`; the gain row `2 layer + v`; the weight base `v + layer
LAYER_BEATS` (contract 3.6: every matrix of a layer at a fixed offset from the layer's
base); the position `pos0 + s`; the step's token. The multiply is by a build constant.
Combinational. Golden `arg_value`.

## seq_row_ok

Whether a row's two arguments are in the receiving unit's accepted range. The ranges are
the units' own accept functions where the unit exists (`dk-elem`'s `state_ok`,
`norm_ok`, `quant_ok`, ..., `dk-mem`'s `w_rd_ok`), else the contract's text
(`seq_table.ranges`). A constant argument was checked once by the generator, which
refuses to write a table with a constant out of range; its result is one ROM bit. An
argument that varies with the call is compared with `[lo, hi]`, a power-of-two multiple
(by mask, so no divider) and, where asked, a power of two. Combinational. Golden `arg_ok`.

## seq_phase_of

Maps the phase index of a step (0 to `4 L + 1`) to its kind and layer: 0 is EMBED (layer
0), the last is HEAD (layer `L`, the layer the head's rows name, contract 2.3), and in
between ATTN, OPROJ, MLP, DOWN of each layer. Combinational. Golden
`seq_table.step_phases`.

## seq_validate

Runs before the first command: every row of every phase of a step, at the call's first and
last step and at the token extremes 0 and `VOCAB - 1`, through `seq_row_ok`. This is
contract 3.9's "the sequencer validates every count before it issues a command", done
once for the whole fixed command set of the call: a failure is status 7 with unit 0 (the
sequencer's own), and no command is written. The token is the one argument that comes from
the hardware during the call; `seq_task` checks it again at each EMBED. About `(4 L + 2)`
phases x their rows x 4 trips: about 5,300 cycles at `l1b` (one trip a cycle or more), once
a call. Golden `validate`.

## seq_policy_flags

The error policy in one place: the flag bits added to every command written after the
call's first refusal. `POLICY = 0` adds none (the call runs to its end, EMBED fed 0);
`POLICY = 1` adds bit 4, VOID, so that each unit can do no work and no memory access for
the command and write stub frames (the kernel study is revising its contract's 3.9 in that
direction after a review). Everything else about the refusal (which one is kept,
running to the end, END) is the same under both. Combinational. Golden `policy_flags`.

## seq_word

Builds the S1 word of a row (contract 3.2): opcode, phase, layer, flags, step, arg0, arg1.
The flags are `PROBE` when the call's probe level reaches the row's level (C25: the
producer writes its probe stream only then), and `A4`, `SPARSE`, `FORCED` copied from the
mode on every command. Combinational. Golden `phase_cmds`.

## seq_end_word

The END command: opcode `0xFF`, phase 15, layer 0, step `n_steps`, the mode flags.
Combinational. Golden `end_word`.

## seq_token_code

The status one done token gives: 4 when its unit, phase, layer or instance is not the
command's (at END the layer is the counter index and is not compared), else its own
status field. A token's instance is `k mod merged`: the `done_mrg` in front of a port with
instances forwards one token from each instance in turn. Combinational. Golden
`token_code`.

## seq_issue

The write half of one phase trip: the next row's word goes to its unit's command port if
the port has room (`full()` is asked first, so the write never blocks the loop), or the
row is skipped when its probe level is off. A written row counts on its done port and adds
the tokens it will owe. Combinational before the write, inside `seq_phase`'s II=1 loop.
Golden `phase_cmds`.

## seq_end_tok

One END token, whenever it arrives. `attn_rmux` and `kv_mem` end on counts (the engines'
frames), so their END tokens come during the call's last phases, not after END: the phase
loop, DRAIN's wait and the END loop all hand such a token here. It is checked (unit,
phase 15, instance); a counter token goes to its stat word, the one token of a unit with
no counter must carry the commands it ran (else 4); the END refusal kept is the lowest
(port, token). Combinational before the stat word's write. Golden `RefSeq.run`.

## seq_take

The phase's best refusal is updated one trip after the token's check: the check (ROM of
the expected instance, the status, the rank) and the compare with the best so far would
otherwise be one path through the loop's recurrence (csynth's critical path). The last
pending update is applied before the loop's exit test. Combinational. Golden
`RefSeq.run`.

## seq_phase_init

The per-port counters of a phase at its start: issued, answered and token index 0, and
each done port's tokens a command and unit id copied from the table into registers, so
that a trip of the phase loop reads them without a ROM access. Why its own stage: the
phase stage was at the size ceiling once its loop rates moved from the directives file
into the core (TAPA reads no directives file). Unrolled: no cycle of its own. Golden
`RefSeq.run`.

## seq_phase

One phase, one loop. Each trip may write one command and take one token:

- **Write** (`seq_issue`). The next row of the phase, if its probe level is on, goes to the
  command bus tagged with its port, when the bus has room; rows leave in table order. A
  written row with a done port counts on that port and adds the tokens it owes.
- **Read.** One token from the done bus. It names its port; it is taken if that port has a
  command outstanding, else held until it has (a unit cannot answer before its command
  reached it; the hold covers benches that offer tokens early).
- **Check.** The k-th command a port answers in a phase is its k-th enabled row
  (generated `SQ_PROWS`), so the token is checked against that row by `seq_token_code`.
  The phase's best refusal is the earliest row's (then the earliest token's): `rank = row
  x 32 + k`. Arrival order does not change it.
- **Token.** The first token of `d_argmax`'s command carries the step's argmax (C16).

The loop ends when every row is written and no token is owed. The sequencer never blocks
on a write while a token is waiting. Cycles: the phase's slowest unit plus about one trip
per row and per token. Golden `RefSeq.run`.

## seq_end

END on the command bus once per command port, in port order, with blocking writes (every
unit reads its END; none waits on the sequencer to do so), then every done port's END
tokens from the done bus: one each from a
unit with no counter, which must carry the number of commands the unit ran (else 4);
counter tokens from `kv_app`, `attn_rmux` and `kv_mem` (two
each), and `d_probe` (probe bytes), each written to its stat word `base + layer x lstride
+ inst` (contract 3.9's layout, `seq_table.stat_words`). A status in an END token (for
example `attn_rmux`'s 9) is the call's refusal if none came before. Cycles: one per END
word (16 at `l1b`) plus one trip per END token, after the slowest unit has ended. Golden
`RefSeq.run`.

## seq_final

The stat words of the call, word 0 to the last, the last write flagged so `st_wr` knows
the call is over: magic, status (code, unit, layer, phase, step of the first refusal),
steps done, the last progress word, loop trips (the call's and per phase kind; at II=1 a
trip is a cycle, but they are trips, not a free-running counter), the END counters, eos,
mode, probe, `n_steps`, `pos0`. One word a cycle. Golden `RefSeq.run`.

## seq_drain

A call refused before its first step (status 1, its scalars; or 7, a count out of range)
runs no step, but every task of the graph was invoked and the attention engines end only
on their frame count. So `dk_seq` writes `d_qkv DRAIN` and `d_anorm DRAIN` (phase 15,
arg1 the `attn_frames` scalar): `d_qkv` feeds and `d_anorm` reads that many stub frames
per engine. Their two tokens are taken, then END as for any call (the kernel study's
`dk_graph`, rule 6). Cycles: the engines' stub frames.

## seq_task

The call. Scalars (status 1) and validation (status 7) first; with either, no step runs
and END is sent at once (every task of the graph is invoked once a call and must end).
Then for every step every phase, the progress word (contract 3.9 word 3: step, layer,
phase) written after each, so a host can read how far a hung call got.

**The refusal rule** (as the kernel study's executable model `dk_graph` defines it at
455e468, `model/test_graph_agree.py`). In the first phase with a nonzero token the
sequencer keeps the first-issued command with a nonzero code (commands go out in dataflow
order, so a consumer's 8 follows its producer's code: the kernel's rule at edc092d); a status-9 token from `attn_rmux` (an engine request
outside its image, sent at the refusal) counts when no command refused. It then runs the
call to its end: every remaining command is issued with the VOID flag (`POLICY = 1`,
`seq_policy_flags`), so units do no work and no memory access for it; EMBED's token is 0
from the next step on. `steps_done` is the refusal's step. Why not stop: the attention engines end on their
frame count (`cfg_frames = attn_frames`, C13) and the memory tasks on the engines'
end-of-call word; a call that stops early leaves them waiting, so their END tokens never
come and the call never returns (`model/test_cmdsim.py::test_stop_rule_hangs`, and the
planted `DEFECT = 3`). Each unit's own rule (3.9: every command moves its frames whatever
its status) makes every command of the remaining steps complete with zeros.

The token fed to EMBED: `tok0` at step 0, then the argmax; 0 after a refusal; 0 always in
forced mode (the embedding reader takes `forced[s]`); a fed-back token at or above `VOCAB`
is the sequencer's own refusal 7 (unit 0) and 0 is fed.

Cycles: the call is the sum of its phases (each its slowest unit plus a trip per row and
per token, `seq_phase`), plus validation, END and the stat words; the sequencer adds about
two trips per command to a phase that the units do not hide.

## Two hang classes

Two ways the composed kernel stopped in RTL while every unit passed its own bench. Both are
structural: they show at any size, never in TAPA's software simulation (no pipelines, no
schedule) and never in a unit bench that supplies its inputs up front; only the kernel's
RTL co-simulation shows them (`sim/tapa/cosim.sh`, `sim/tapa/cosim_diag.py`).

- **Hang class 1: a stalled pipeline holds a word.** Vitis HLS under TAPA pipelines every
  innermost loop without a pragma, in the stall style. A loop that takes a word by a
  blocking read and passes it on then keeps the word until the next word arrives. If the
  next word depends on this one having left (a command whose done token the sequencer waits
  for), the kernel stops. Seen in the command demultiplexer and the done merge. Cure: the
  pipeline off on such loops (`GL_NOPIPE()` in `hw/glue/glue.h`), or a polling loop.
- **Hang class 2: a read scheduled before its request.** "Write a request on stream A, read
  the answer on stream B" in straight-line or unrolled code: Vitis may schedule the read
  first. Seen in `d_qkv`'s acknowledgement reads. Cure: a polling loop of its own
  (`while (a.empty()) {}` then `read()`), which works under g++, TAPA and HLS.

`seq_tick` reads the clock non-blocking for both reasons: no loop of the sequencer waits on
the clock.
