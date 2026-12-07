# Operator harness walkthrough

The operator slot puts a dataflow unit in the forward pass of a model: per **call** the
shell streams the call's input frames (the *stream operand*) into the unit, serves the
unit's reads of resident operands (weights, a bias, keys and values) from card memory,
and writes the unit's output frames back. Three AXI masters, one per region: `m_axi_in`
(the feeder), `m_axi_res` (the unit's reads), `m_axi_out` (the drain). One section per
module, shell first, then the two built-in units.

```
            AXI-Lite                     op_control (op_csr, counters)
               |                              | start, cfg_*, operand table
  m_axi_in  -> op_in_port (op_feed) -- in_* -->  +--------+ -- out_* --> op_out_port -> m_axi_out
                                                 |  unit  |              (op_out_gate, mp_drain)
  m_axi_res <- mp_rd_adapter <------ req/rsp --> +--------+           op_checksum on out_*
```

## op_csr

**What it does.** The AXI-Lite register file (map in `model/csr.py`): 24 read-write
words (unit select, frames, frame bytes, `cfg_user`, the output region and the operand
table of `N_OPND` entries of base and bytes), the START strobe, and the read-back of
STATUS (four flags and the completed-call count), RESULT (bytes produced), the 20
counters and the checksum.

**Why this shape.** The per-call protocol is the measured host cost: a register write is
1.5 to 3.2 us and a read 3.3 to 6.4 us from Python, so the host writes only the words that
changed since the last call, one START, polls one STATUS word and reads one RESULT word.
The call count in STATUS lets a single read say "this call is finished" even if the read
overtakes the START write on the bus. Counters are read only on request.

**Timing.** A write takes effect 1 cycle after both AW and W are accepted (START is a
1-cycle pulse then); a read returns 1 cycle after AR is accepted.

## op_control

**What it does.** Reset synchronizer, the register file, the call state and the
counters. `start` is START unless a call, its drain or its checksum is still busy;
`run` is high from start until the unit's `done`; the call count increments at `done`;
RESULT is the output beats of the call times the beat bytes. Two memory-path counter
sets (`mp_counters`): one on the resident port and the output stream, one on the
feeder's port and the input stream.

**Why this shape.** Reusing `mp_counters` twice gives the operator the same counter
semantics as the memory-path harness (busy cycles, requests, beats, stalls, occupancy),
per port, without a second implementation.

**Timing.** START write to unit `start`: 1 cycle; `done` to `run` low and the count
advanced: 1 cycle. START is tested against `busy` registered (set by the start itself), so
the drain's and the checksum's idle compares stay out of `start`'s fan-out into the units
(that was the kernel's slowest path at 350 MHz); a START is accepted from the second cycle
after the call went idle, and the host's START always comes later than that (it reads
STATUS idle first).

## op_checksum

**What it does.** Registers each output beat the drain accepts, then folds and sums it
with the memory-path checksum (`mp_checksum`); idle while neither holds a beat.

**Why this shape.** Without the register, a unit's output (a RAM read in the reference
unit), the unit select's multiplexer and the fold's XOR tree were one path, the slowest of
the kernel at 300 MHz. The checksum is the same; it is ready one cycle later, and `busy`
covers that cycle.

**Timing.** 3 cycles from an accepted beat to the updated checksum.

## op_counters

**What it does.** Holds the shell's counters: two memory-path counter sets
(`mp_counters`), one on the resident port with the output stream and one on the feeder's
port with the input stream, and `op_active` on the resident port. Purely structural.

**Why this shape.** It keeps `op_control` to the call state and the registers, and
reuses the memory-path counters unchanged.

**Timing.** As its children.

## op_active

**What it does.** Counts `res_active_cycles`: the cycles of a call in which the resident
port is in use, that is a read outstanding at the memory (the adapter's occupancy above
0), a read address offered (ARVALID) or read data offered (RVALID).

**Why this shape.** Port efficiency over the whole call charges a unit's non-memory
phases (a selection preamble, the output tail) to the memory; over the active cycles it
measures the port itself, so a projection that adds its own compute term does not count
the preamble twice. The condition (an OR of three signals) and the run flag are
registered, and the counter adds the registered bit one cycle later: the count is
exactly the undelayed one (the reads of a call end before its `done`, and the host reads
the counter after the drain), and no logic sits in front of the 64-bit adder.

**Timing.** 2 cycles from a cycle's port state to the count.

## op_feed

**What it does.** Reads the stream operand (operand 0: `nbytes` from `base`) with the
memory-path pass-through reader (maximum-length requests cut at page ends) and presents
it in order as the unit's input stream, marking `in_last` on the last beat of every
`frame_bytes` frame. `idle` says every beat has been delivered (the runtime checks it:
a unit that leaves input unread is an error, not a silent truncation).

**Why this shape.** The reader is `mp_passthrough` as it is, so the feeder's memory
behaviour is the measured pass-through (port efficiency 0.998 to 1.000 on the card).
Frames are counted, not divided: the host writes the frame size, the feeder counts.

**Timing.** First request 1 cycle after start; a response beat leaves combinationally.

## op_in_port

**What it does.** Wires the feeder to its own AXI read adapter (`mp_rd_adapter`) on
`m_axi_in`. Purely structural.

**Why this shape.** One master per region, so the stream, the resident reads and the
output never queue behind each other's requests, and each can sit on its own HBM
pseudo-channel.

**Timing.** As its children.

## op_out_gate

**What it does.** Between the unit's output and the drain: passes beats while the output
region has room (`out_bytes`), accepts and drops the rest, and marks the drain's last
beat (the last frame of the call ends, or the region fills).

**Why this shape.** Card tensors can be outputs of a call and inputs of the next: a unit
that produces more than its region holds must not overwrite the neighbouring tensor. The
result word still counts every beat the unit produced, so the runtime raises on a wrong
length. The room flag is a register so that `u_ready` never waits on a 32-bit compare
(the memory-path pitfall: a compare in front of the stall counters missed 300 MHz).

**Timing.** Combinational data path; the room flag updates 1 cycle after each beat.

## op_out_port

**What it does.** Wires the gate to the memory-path drain writer (`mp_drain`, 16-beat
bursts in order from `out_base`) on `m_axi_out`. Purely structural.

**Why this shape.** The drain flushes its final partial burst once, on the beat the gate
marks last; marking every frame's last beat would cut a short burst per frame.

**Timing.** As its children: a burst starts 1 cycle after its beats are buffered.

## op_unit_select

**What it does.** Connects one of the kernel's units to the shell (`UNIT_SEL`); the
others see no start, no input, no request ready and no response.

**Why this shape.** A bitstream carries the baseline and several units; the host picks
one per call by a register, not by a new image.

**Timing.** Combinational.

## op_passthrough

**What it does.** Input frames out unchanged; `done` after `cfg_frames` frames. Reads no
resident data. The slot's baseline: the shell's own data movement with no compute.

**Why this shape.** It isolates the shell's cost (floor per call, feeder and drain
throughput) from any unit's, and it lets a call's output be chained into the next call.

**Timing.** Combinational from input to output; `done` 1 cycle after the last frame's
`out_last` handshake.

## op_ds_fetch

**What it does.** The request side of `op_dense_small`: with the bias flag, one 4-beat
request for the bias (operand 2), then a fence until it has arrived; then, per frame, the
weight columns of operand 1 in maximum-length sequential requests cut at frame and page
ends.

**Why this shape.** The two resident operands may sit on different pseudo-channels, and
the order of one AXI ID's responses across channels behind the HBM switch is not
something to rely on, so the bias is read to completion before the first weight request
(a fence) rather than interleaved on one tag. The frame's last request is detected with
two compares side by side (frame left <= 16, frame left <= page left) instead of comparing
after the min: 2 fewer logic levels on the slowest path of the unit.

**Timing.** First request 1 cycle after start (with the bias: the weights follow the
fence, about one memory round trip later).

## op_ds_mac

**What it does.** Holds one input beat (32 int8 activations); for weight beat `i`
(column `i`: one int8 weight per output lane) registers activation `i mod 32` and the
beat, multiplies the 32 lanes (int8 x int8 into 16 bits, exact), accumulates into 32
int32 lanes, and after a frame's last column streams the lanes out as 4 output beats.
With the bias flag the first 4 response beats of a call are the bias, which starts every
frame's accumulators.

**Why this shape.** Beat-serial: one column per cycle, 32 multipliers, accumulators in
registers (32 lanes is small; the full-size reference unit keeps them in a RAM). The
operand registers in front of the multipliers took the 32:1 activation select out of the
multiply path (out-of-context routed WNS +0.25 ns before, +0.40 ns after, at 300 MHz).

**Timing.** Weight beat to operand registers 1 cycle, to product registers 1 cycle, to
the accumulators 1 cycle; a frame's output starts 3 cycles after its last column and
takes 4 beats; one column per cycle in steady state (one bubble per 32 columns while the
next input beat loads).

## op_dense_small

**What it does.** `y = W x (+ b)` for frames of `N_IN = 32 x cfg_user[15:0]` int8
activations, `W` int8 [32, N_IN] column-major (operand 1), optional `b` int32 [32]
(operand 2, `cfg_user[16]`), 32 int32 sums per frame. Wires `op_ds_fetch` and
`op_ds_mac` and counts frames for `done`.

**Why this shape.** A small exact matvec that exercises every path of the slot: the
stream, two resident operands on (by default) two channels, the fence, output frames of
several beats, and `N_IN` set per call rather than per bitstream.

**Timing.** About `N_IN + 4` cycles per frame when the port keeps up (`N_IN` weight beats
of 32 bytes); `done` 1 cycle after the last frame's last output beat.

# The call sequencer (opt-in: `asp deploy build --sequencer`)

**Experimental, frozen.** The sequencer is kept as it is and not extended; it has known defects, listed in `docs/ROADMAP.md` ("Experimental and frozen"), and is a roadmap item for better tooling. A study should not rest its evidence on it; drive calls from the host.

A program of calls runs on the card without the host between them. The sequencer never reads model data: it
replays, call by call, the register protocol the runtime uses today (`runtime/card.py`:
the configuration words that changed, START, STATUS polls, RESULT), so its golden model
is the runtime's own `csr.call_registers` and `engines.table_registers`
(`model/seq.py::run`). Its only variables are the token counter and four token-indexed
values `V[i] = init + t * stride`. With the option the kernel's AXI-Lite port reaches
the shell through `op_seq_hostgate` and `op_seq_xbar`; `op_seq` is the crossbar's
second master and owns the window 0xE00..0xEFF; `op_cfg_hash` hashes the configuration at
every unit start, so a host-driven and a sequencer-driven run can be compared.

```
 host ─ op_seq_hostgate ─┐                    ┌─ op_csr ∥ op_eng_regs ∥ op_soft_reset (unchanged)
                         ├─ op_seq_xbar ──────┤
 op_seq (op_seq_bus) ────┘   (axi_lite_xbar)  └─ op_seq_regs (0xE00..0xEFF)
 op_seq: op_seq_regs ─ program store, trace (asp_ram_sdp) ─ op_seq_fetch ─ op_seq_step
         op_seq_ahead ─ op_seq_compare (op_seq_walk) ─ op_seq_shadow ─ op_seq_issue
         op_seq_tokens ─ op_seq_wait ─ op_seq_bus ─ op_seq_trace
         op_cfg_hash (shell side: start, cfg_*)
```

## op_seq_hostgate

**What it does.** Sits on the host's AXI-Lite port. A write is decided when its AW is
first offered: while the sequencer is busy, a write to the shell (any offset outside
0xE00..0xEFF, SOFT_RESET aside) is taken, answered OKAY and dropped, with one pulse on
`dropped` (the sequencer halts with HOST_WRITE at its next record); every other write
passes, its W only after its AW. Reads pass untouched.

**Why this shape.** The decision is registered, so the AW the bus sees never changes or
drops while it waits (busy can change in that time). Answering OKAY follows op_csr's
convention for offsets it does not hold; SOFT_RESET passes so the host can always stop a
running call. Proven: no shell write passes while busy, W follows AW, the channels keep
the valid/ready contract (`fv/op_seq_hostgate_props.sv`). **The start race:** START's B
reaches the host one cycle before busy rises, and the host's next write is decided in the
cycle after that B, on that cycle's busy: no slack. Proven in three links: op_seq_regs
pulses start in the cycle START's B is first offered (`fv/op_seq_regs_props.sv`),
op_seq_step is busy the cycle after (`fv/op_seq_step_props.sv`), and, with that as its
assumption, the gate drops a shell write decided in the cycle after START's B. The
crossbar between them (no latency) passes B on in that cycle or later; later, busy is low
only if the program has halted since, when the write may pass. Each link fails on a
one-cycle-late mutant (start registered once more, the step's start registered, the
gate deciding on last cycle's busy). **Composed** (`fv/op_seq_hostpath_props.sv`): the
gate, the crossbar (the vendored PULP cells themselves) and op_seq_regs joined as the
kernel joins them, with only op_seq_step abstracted by its two proven busy facts: no AW or
W of a host write to the shell is taken on the shell's bus while busy (a symbolic shell
address the sequencer's master never writes tells host writes apart). The crossbar's B
path is then in the model, not assumed. A host write still in flight when START is sent
is covered by the gate holding one write until its B (the PULP demux alone would forward
START's AW to the window once the earlier W has passed, before its B). The same proof
shows op_seq_regs takes every write with the address and data its master paired, so
START and ABORT pulse only for a write to CTRL with that bit set. It fails on a gate that
never drops, a too-wide window decode, a START one cycle late and a crossbar that hands
the sequencer's write the host's data.

**Timing.** A write: 1 cycle to decide, then AW, then W, then B (a passed write is about
two cycles slower than without the gate); reads combinational.

## op_seq_xbar

**What it does.** The vendored PULP `axi_lite_xbar` (axi v0.39.11, unmodified) with two
masters (the gated host, the sequencer) and two slaves (the shell's register bus; the
sequencer's window), in flat ports. One address rule: 0xE00..0xF00 to slave 1, every
other address to slave 0 (the default port: the shell answers every offset, as before).

**Why this shape.** Adopted, not written (the project's rule: adopt known-good cells): a known crossbar with its
own arbitration and ordering. No spill registers (`NO_LATENCY`): the register bus is
not on a critical path and each master has one transaction in flight. Its reset is the
shell's registered `rst_ni`. In simulation its arbiters' assertions are checked from the
end of the reset (fastsim program mode turns assertions on after it: a synchronizer
flop is random for the first two edges under random initial state).

**Timing.** A request reaches its slave in the cycle it is offered once granted;
the round-robin grant is in the same cycle.

## op_seq_regs

**What it does.** The sequencer's registers in op_csr's style: CTRL (START when idle,
ABORT when busy), N_TOKENS, ENTRY, V_INIT[4], V_STRIDE[4] (held while a program runs),
the program-store window (PROG_ADDR auto-increments per PROG_DATA write, one write pulse
to the store each), the trace window (TRACE_ADDR auto-increments per TRACE_DATA read),
and the read-back of STATUS (busy, done, error, host write dropped, hash overrun, halt
code, PC), TOKEN, CALLS, CYCLES, ERR_INFO, TRACE_COUNT, MAGIC "OSQ1", CAPS and the three
hash words.

**Why this shape.** One AXI-Lite slave like the shell's, so the host's access pattern is
the one it already has. While a program runs, host writes to its parameters, the program
store and a second START are dropped without a flag: the program and its
parameters are fixed for the run; the flag (`dropped`) is kept for writes to the shell,
which would change a running call. The trace memory has one cycle of read latency, so a read after
a TRACE_DATA read or a TRACE_ADDR write waits one cycle (arready held low).

**Timing.** As op_csr: a write takes effect 1 cycle after both AW and W are accepted, a
read returns 1 cycle after AR.

## op_seq_fetch

**What it does.** Reads one record (eight 32-bit words) from the program store into the
record register the expander, the waiter and the step read.

**Why this shape.** The store is one `asp_ram_sdp` (records from word 0, the operand
table after them), so the step and the expander share its read port; the fetch owns it
except while the expander reads table entries.

**Timing.** 9 cycles from `go` to `done` (one word per cycle, the store one cycle late).

## op_seq_step

**What it does.** The program counter. Per record: wait for the lookahead to finish,
then check a failed call, abort, a dropped host write and the PC; fetch (unless
`op_seq_ahead` already has this record); decode: a CALL (its unit in range) to the
compare (unless already compared), then to the issue, then its wait to the waiter, then
its trace entry; a WRITE to the issue; LOOP: the next token, back to ENTRY while
`t + 1 < N_TOKENS`; HALT. The first failed check halts with its code (`model/seq.py`
ERR_*) and ERR_INFO (the PC, or the STATUS or RESULT word behind it).

**Why this shape.** The step holds no data: the record lives in `op_seq_fetch`, the
token values in `op_seq_tokens`, the configuration in the shell, the shadow in
`op_seq_shadow`. It keeps the record's opcode and unit from the decode, because the
record register moves on to the next record while a call runs. A failed call halts only
after the lookahead is done, so nothing of the lookahead is left running. Its golden is
the whole program, `model/seq.py::run`, checked in the op_seq bench against a stand-in
shell for every halt code.

**Timing.** 9 cycles of fetch (none when prepared) and 1 of decode per record, then the
compare's (when not prepared), the issue's, the waiter's and the trace's cycles; a LOOP
takes its fetch and 1 cycle.

## op_seq_tokens

**What it does.** The token counter `t` and the four values `V[i]`: loaded (`t = 0`,
`V = V_INIT`) at a program's start, `t + 1` and `V[i] + V_STRIDE[i]` (64 bits, wrapping)
at each LOOP.

**Why this shape.** The sequencer's only arithmetic on its own state (the design's
data-blind rule): a record may add a `V[i]` to `cfg_user`, the stream base or the output
base, which is how N tokens' streams and output slots move without the host.

**Timing.** 1 cycle.

## op_seq_walk

**What it does.** Walks the configuration words of one CALL in the runtime's order:
the seven scalars (unit, frames, frame bytes, `cfg_user`, output base low and high,
output bytes), then each operand entry's base low, base high and bytes, then, when the
record has an engine block, each engine's entries 1..3. For the current word it gives
the register offset, the shadow index, the operand-table entry and word it reads and its
kind (`model/seq.py::WALK_KINDS`).

**Why this shape.** Counters (word, operand, engine entry, engine) instead of a table of
offsets: the offsets follow from `model/csr.py` and `engines.table_offset` by shifts, and
the walk's golden (`config_walk`) is checked to give exactly `call_regs`' keys in order.

**Timing.** 1 cycle per step (`next`).

## op_seq_compare

**What it does.** For a CALL, each word of the walk: its value from the record or from
the operand table in the store (0 for the empty entry), plus a token value where the
record binds one (a high word adds the low word's carry), compared with the shadow's
valid word; a word that differs is stored in the shadow and marked to be written. It
writes nothing to the bus. Checks every entry index against the table's size first
(BAD_INDEX, nothing queued).

**Why this shape.** Comparing is split from writing so that the next call's comparison
runs while the current call runs (`op_seq_ahead`); after the call only its changed words
are written. The comparison has a cycle of its own (S_CMP registers the value and whether
the shadow holds it; S_DEC acts on it), so the walk's step no longer hangs on the table
word, the add and the 32-bit compare: the expander this replaced had a 14-level path from
the walk's counters through the compare back into them (out-of-context WNS +0.122 ns).

**Timing.** 3 cycles per word (4 with a token value); done 1 cycle after the last word.
Off the gap between calls whenever the call before it runs longer than the comparison.

## op_seq_shadow

**What it does.** The register shadow: per configuration word the last value given to
the shell or queued for it, with its register offset, in one `asp_ram_sdp`; a valid bit
(the word holds a value in this run) and a dirty bit (queued, not yet written) per word.
The issue reads the lowest dirty word, found by the vendored PULP `lzc` (trailing zeros of
the dirty bits). A priority scan stood in for it until lint was taught (2026-11-24) to give
Verilator the cell's package (`cf_math_pkg`) below our own modules (`lint/pkgs.py`); the
bitstreams `opseq2` and `opseqspa` were built with the scan (the same function).
Cleared at a program's start; a WRITE record makes every word invalid.

**Why this shape.** The runtime writes only the words that changed (its register shadow,
`runtime/card.py`); the sequencer does the same, so the shell's configuration at every
START, and the order of the writes (lowest walk index first, the runtime's order), are the
runtime's. Holding the queued words in the shadow itself needs no second memory: the
value queued is the value the shadow must hold.

**Timing.** The word at an index one cycle after it is addressed; the first dirty word
one cycle after it became first.

## op_seq_issue

**What it does.** For a CALL, writes each queued word, lowest index first, then START;
for a WRITE record, its one word (plus a token value where bound), after which the
shadow forgets every word. A WRITE to a protected word is answered ERR_PROT at once and
nothing is written: the shell's CTRL (a START the waiter would take for the next CALL's:
on the card a program halted "done, no error" with two wrong outputs), SOFT_RESET (it ends
whatever runs) and the sequencer's own window (its CTRL can ABORT the run), compared on
the word the bus sees (`model/seq.py::protected`).

**Why this shape.** The only writer of the shell's registers in the sequencer, one
transaction at a time through `op_seq_bus`; so the one place a protected write can be
stopped before it reaches the bus. The step keeps the PC at the refused record.

**Timing.** Per queued word 1 cycle to read it, then its bus transaction (about 5 cycles
through the crossbar); START likewise; done 1 cycle after the last response.

## op_seq_ahead

**What it does.** When a call's wait starts, fetches the next record (PC + 1) and, if
it is a CALL of a unit in range, has it compared into the shadow; holds it as prepared
(with the compare's halt code) until the step takes it. Any other record is only
fetched.

**Why this shape.** The call runs for hundreds of cycles at least; the fetch (9 cycles)
and the comparison (3 to 4 per word) of the next record need not wait for it. Only the
record after a CALL is prepared, in the same token (a LOOP changes the token values), so
the shadow is never compared against values the program has not reached. A call that
fails leaves the prepared record unwritten (the issue never runs) and the next program's
start clears the shadow.

**Timing.** 1 cycle to launch, the fetch, the comparison; ready 1 cycle after.

## op_seq_arb

**What it does.** Shares the fetch, the compare and the program store's read port
between the step and the lookahead: either one's fetch or compare request goes through,
the fetch reads the lookahead's record index while it fetches (else the PC), and the
store is read by the compare while it runs (else by the fetch).

**Why this shape.** The two never ask at once (the lookahead runs only while the step
waits for a call, proven in `fv/op_seq_step_props.sv`), so the sharing is a few muxes;
kept apart so that neither the step nor the lookahead holds the other's wiring.

**Timing.** Combinational.

## op_seq_wait

**What it does.** Waits for one call as the runtime does: polls STATUS until the call
count is one more than last seen and busy is low, checks FEED_IDLE, reads RESULT and
compares it with the record's expected bytes (taken at `go`, as is the watchdog: the
record register moves on while the call runs), under the record's watchdog (2^k cycles);
a call count that jumps is ERR_CALLS. On ABORT it writes SOFT_RESET and polls until
busy falls. `init` reads the call count once, at the program's start.

**Why this shape.** The checks are the host's (`runtime/card.py::_Card.run`), so a call
that fails on the card fails the same way under the sequencer. Two checks the host makes
implicitly are explicit here: a shell still busy at a program's start
(a call of an earlier run, or of the host) halts the program before it writes anything
(ERR_BUSY), and a STATUS showing the old count with busy low means the shell never took
the START (ERR_START: `op_control` ignores a START while busy). A watchdog halt ends its
call by SOFT_RESET, as ABORT does, so no halt leaves the shell running; a kernel with the
sequencer always has `op_soft_reset` (`asp deploy build` refuses `--sequencer` without
`--soft-reset`). What the waiter cannot see: a host SOFT_RESET during a call ends it
with one zero beat per missing frame, and for a unit with one output beat per frame RESULT
is then still the expected byte count; such a data error shows only in the outputs.

**Timing.** One bus read per poll (about 4 to 6 cycles through the crossbar), then one
RESULT read; done 1 cycle after the last response.

## op_seq_bus

**What it does.** The sequencer's AXI-Lite master: one transaction at a time, from the
expander (first) or the waiter, the response back to the client that asked.

**Why this shape.** One transaction in flight keeps the order of the writes trivially
the program's and makes every response unambiguous. Proven: the channels keep the
valid/ready contract, one transaction in flight, every response to its client
(`fv/op_seq_bus_props.sv`).

**Timing.** Request to AW/W (or AR) 1 cycle; response pulse 1 cycle after B (or R).

## op_seq_trace

**What it does.** Counts cycles from a program's start, stamps each START's answer and
each call's end as the waiter saw it, waits for the call's configuration hash
(`op_cfg_hash`'s count; not on an error) and writes one 4-word entry per call (call
index, unit, halt code; the two stamps; the hash) into the trace memory, which wraps.

**Why this shape.** Per-call records for the host to read after the run, the hash list
being what is compared with a host-driven run. It keeps the last 512 calls; a longer
program is checked through `op_cfg_hash`'s chain instead (HASH_ACC read before START and
after the halt, `seq.hash_chain(hashes, start)`), which covers every START, and the
host reads the kept entries oldest first from where the trace wrapped.

**Timing.** The entry is written 1 cycle after the hash is counted.

## op_seq

**What it does.** Wires the sequencer: registers, the program store (`asp_ram_sdp`,
`2^REC_AW` records then `2^TAB_AW` table entries; 16 KiB each by default) and the trace
memory (`asp_ram_sdp`, `2^TRACE_AW` entries of 16 bytes), fetch, step, tokens, expander,
waiter, bus master and trace.

**Why this shape.** Structural: every job is a module of its own above.

**Timing.** Per call (measured on fastsim): the gap from one call's done to the next
call's start is the waiter's detection, RESULT, the trace and the issue of the next
call's changed words; its fetch and comparison ran while the call ran.

## op_cfg_hash

**What it does.** At every unit start (the shell's `start`), captures the configuration
words (`model/seq.py::cfg_words`: unit select, frames, frame bytes, `cfg_user`, the
output region, the operand table and every engine's table) and folds them into a CRC-32
(zlib's, bit 0 first) one word per cycle; keeps the last hash, a CRC chained over every
hash since reset and their count, and a sticky overrun when a start comes while it is
still hashing.

**Why this shape.** One number per START that both runs, host-driven and
sequencer-driven, give if and only if their configurations agree word for word (up to
CRC collisions); the capture register lets the next call's words change while the
previous configuration is still being hashed.

**Timing.** N_WORDS + 2 cycles from the start pulse to the new hash, chain and count.
