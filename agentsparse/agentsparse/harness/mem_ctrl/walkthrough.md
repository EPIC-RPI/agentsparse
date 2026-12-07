# mem-ctrl walkthrough: a model memory controller, module by module

This is **a model controller of ours**, written to be read. It is not the vendor
controller of the site card (that one is hard IP and undocumented inside); it does what
every published controller model does (Ramulator 2.1 is the reference we followed), in a
readable form, so a research unit can sit *inside* it and be studied.

If you know a pipelined RISC-V core, the controller has the same shape: a front end that
turns user requests into fixed-size operations (decode), a window of in-flight operations
(a reorder buffer), state that says which operation may issue (a scoreboard, with DRAM
timing rules in place of register dependencies), a **two-stage issue** (pick, then
issue), and in-order retirement (the return buffer).

```
 user request ──> mc_split ──> [request slot] ──> mc_addr_map ──> mc_queue (window, arrival order)
 (memory-path                   mc_req_pass /                      │ waiting entries, their banks/rows
  req_* stream)                 mc_req_dedup                       v
                         mc_hits (per entry: row open?)    mc_policy (guard facts, registered)
                                     │                             │
              stage P:  mc_sched ── picks next cycle's RD and row command (registered)
                                     │      ^ next-cycle legality (timers' ok_next)
              stage I:  mc_cmd ──── checks the picks against the state now, issues ──> DRAM buses
                          ^   mc_refresh (PREA, REF)        mc_banks / mc_chan (timers) <──┘
                                                                            DRAM (Python device model,
 user response <── mc_return <── [read slot] <── mc_rd_track <── read data   timing checker)
 (rsp_* stream)   return buffer    mc_rd_pass /     labels each beat
                  (arrival order)  mc_rd_mask       with its return slot
```

`mc_front` = split + request slot + address map + queue; `mc_core` = `mc_scheduler`
(hits, policy, stage P) + `mc_dram` (banks, channel timers, refresh, stage I); `mc_back` =
read tracking + read slot + return buffer; `mc_top` wires the three. The harness's
counters (`mc_counters`) sit outside the controller, in `mc_bench_top` and `mc_sim_top`,
and observe it through its event port; `mc_port` (simulation only) can put the card's
platform in front. Every module with behaviour names one golden function in `model/` and
has its own testbench in `tb/<module>/`.

**Clock.** The controller runs at the DRAM command clock (tCK; 900 MHz for the U280 set),
one row command and one column command per cycle on HBM (one command on DDR5).

**Why two issue stages.** The first version decided and issued in one cycle: every cycle
it compared every entry's row with its bank's open row, searched for the oldest ready
entry twice, and fed the result straight into the timers. That path was 3.2 ns at depth
64 in ASAP7 (310 MHz) against a 1.11 ns clock. Now stage P picks on registered state and
**predicted** legality (each timer says whether it will be satisfied next cycle, assuming
the commands issuing now do issue), and registers its picks; stage I checks them against
the state of that cycle and issues them. The decision latency is one cycle (two under
FCFS). The predictions are exact when the issuing commands do issue and pessimistic when
one does not, so a pick is always legal when it issues: `EV_DROP` counts the cycles it
would not have been, and every test requires zero.

## mc_timer

**What it does.** One DRAM timing rule of N clocks, such as "a RD may follow an ACT to the
same bank only RCD cycles later". The command that starts the rule loads N-1 into a
down-counter; `ok` is high when the counter is zero. `ok_next` says whether `ok` will be
high next cycle if the command pending now (`pend`) issues.

**Why this shape.** A controller is mostly a set of such rules. Ramulator stores the cycle
of every past command and compares against it; hardware keeps one small counter per
rule. `ok_next` is what lets the scheduler decide a cycle ahead.

**Timing.** Start in cycle t: `ok` low in t+1 .. t+N-1, high from t+N.

## mc_addr_map

**What it does.** Cuts a transaction address into bank (bank group and bank in group),
row and column with fixed bit slices whose positions are generated from the address map:
`u280` is the map the card's HBM configuration uses (row | BG1 | bank | column | BG0),
`rbc` is row | bank | column. Used once per request, at enqueue.

**Why this shape.** Slices, no hashing, as Ramulator's mappers. Decoding once and storing
the fields keeps one decoder per entry off the scheduler's path.

**Timing.** Combinational.

## mc_first_set

**What it does.** The lowest set bit of a vector, as a binary tree log2(N) levels deep,
stored as a heap (node i has children 2i and 2i+1; the leaves are the request bits).

**Why this shape.** A priority loop synthesises to a chain N deep; the tree is log2(N).

**Timing.** Combinational.

## mc_pick_oldest

**What it does.** The oldest entry with its request bit set: the first one at or after
the queue head, or, if there is none, the first one at all. Two `mc_first_set` trees
answer both questions at once; the "at or after head" mask comes registered from
`mc_queue`.

**Why this shape.** Entries are allocated in arrival order round a circular buffer, so
age is distance from the head. The first version rotated the vector by the head (a barrel
shifter) and compared every index with the head; both are gone from the path.

**Timing.** Combinational.

## mc_bank

**What it does.** The controller's copy of one bank: closed, or open with a row, and five
timers (RCD, RAS, RC, RP, RTP). Outputs what may issue now (`act_ok`, `rd_ok`, `pre_ok`)
and next cycle (`*_n`). A pending row pick on the bank is predicted as "ACT or PRE":
either one forbids any command to that bank next cycle, so nothing is lost.

**Why this shape.** The bank states of the JEDEC diagram that matter for reads
("activating" = open with RCD running, "precharging" = closed with RP running), as in
Ramulator's bank-level rules.

**Timing.** A command in cycle t changes the outputs from t+1.

## mc_banks

**What it does.** One `mc_bank` per bank, gathered into vectors. Structural.

**Why this shape.** Each bank decodes its own commands, so the array is only wires.

**Timing.** As `mc_bank`.

## mc_chan

**What it does.** The rules above one bank: CCD_S/CCD_L (RD to RD), RRD_S/RRD_L (ACT to
ACT), at most four ACTs in any FAW window (a ring of four timers), RFC (REF to anything);
now and next cycle, per bank group.

**Why this shape.** Ramulator's channel and bank-group constraints. A REF is never
pending: it issues only while the refresh manager has stopped the scheduler.

**Timing.** A command in cycle t changes the outputs from t+1.

## mc_queue

**What it does.** The scheduler's window: `QUEUE_DEPTH` requests in arrival order round a
circular buffer, each with its bank, row, column and return-buffer slot. An entry waits
until its RD issues, then until its data has arrived (done); the oldest done entry
retires. Also keeps the "at or after head" mask as a register.

**Why this shape.** Ramulator's request buffer. The queue and the return buffer allocate
together in arrival order, so an entry's index is the low bits of its return slot: a
returning beat names its entry by its slot. Retiring when done (not when the user takes
the data) is what separates the window from the return buffer.

**Timing.** An event in cycle t shows from t+1.

## mc_hits

**What it does.** One bit per entry: its row is the open row of its bank. Set at
allocation from the bank's state (and the command issuing in that cycle), then changed
only by the commands to its bank: an ACT sets the entries of the opened row, a PRE or PREA
clears the bank's.

**Why this shape.** Recomputing every entry's compare with its bank's open row each cycle
was on the critical path. The incremental update lands a cycle after the ACT; a RD can
follow its ACT only RCD cycles later, so nothing is lost.

**Timing.** A command or an allocation in cycle t shows from t+1.

## mc_policy

**What it does.** Registers the facts the two starvation guards need: per bank, whether a
waiting entry hits its open row; the oldest waiting entry, its bank, and whether it waits
for that bank to close.

**Why this shape.** A queue-wide OR and a third oldest-first search, off the pick's path.
A guard fact a cycle old never makes a command illegal (the timers decide legality); it
only delays a guard by one cycle.

**Timing.** The outputs in cycle t+1 describe the queue in cycle t.

## mc_sched

**What it does.** Stage P: of the waiting entries whose command will be legal next cycle,
the oldest RD (a row hit) and the oldest row command (ACT on a closed bank, PRE on a bank
open on another row), registered with their fields. FR-FCFS: every waiting entry
competes; FCFS: only the oldest (known a cycle late, so FCFS decides in two cycles). The
guards: no PRE to a bank a waiting entry hits unless the oldest asks; no RD to the bank
the oldest waits to precharge. The entry whose RD is issuing now is not picked again.

**Why this shape.** FR-FCFS (Rixner et al., ISCA 2000; Ramulator 2.1 `frfcfs.cpp`) on
predicted legality.

**No starvation.** Once an entry is the oldest waiting one it stays so until its RD
issues. The guards reach it within two cycles; then its bank closes (RAS, RTP), reopens
(RP, RC, RRD, FAW), the row opens (RCD) and the RD waits for the bus (CCD). Each step is
won by the oldest entry whenever it is legal, lost at most every other cycle on a single
command bus, and one refresh may come between. `model/sched.py::oldest_wait_bound` adds
these up; it does not depend on the queue depth, and `sim/test_mc_top.py` asserts it
under random traffic for every timing set and both schedulers.

**Timing.** Picks registered one cycle after the state they were made on.

## mc_refresh

**What it does.** Every REFI cycles: stops the scheduler (`busy`), closes every open bank
with one PREA as soon as each may close, then issues REF when every bank is closed with RP
and RC elapsed and the previous RFC is over.

**Why this shape.** All-bank refresh, what the card's controller is configured to do, as
Ramulator's `all_bank.cpp`. `busy` also stops stage I, so a pick made just before refresh
began is dropped, not issued beside a PREA.

**Timing.** State changes from the next cycle.

## mc_cmd

**What it does.** Stage I: checks the registered picks against the state now and puts them
on the buses: refresh first, a row command never on the RD's bank, with one bus the RD
wins. A row pick is an ACT exactly when its bank is closed now. Reports what issued
(`cmd_ev`) and what was pending (the commands the timers' predictions assumed).

**Why this shape.** Ramulator's HBM controller (a row and a column slot per cycle) and its
generic controller (one command per cycle) for single-bus standards.

**Timing.** Combinational.

## mc_split

**What it does.** The front end: one user request (address, 1..`MAX_BURST` beats, tag)
becomes that many one-beat transactions, in order, the last one marked; the next request
is accepted with the current one's last transaction.

**Why this shape.** DRAM serves fixed-size transactions. A request never crosses a page,
so only the in-page address bits count (a 23-bit incrementer was a critical path).

**Timing.** First transaction 1 cycle after the request is accepted; one per cycle.

## mc_req_pass

**What it does.** The request slot's baseline: every transaction goes to the queue
unchanged and is fetched.

**Why this shape.** The pass-through a request-side unit is compared against.

**Timing.** Combinational.

## mc_req_dedup

**What it does.** A request-slot unit: with `cfg` bit 0 set, a transaction to the same
address as the one before it is marked `reuse` (it takes a queue entry but is not
fetched; the return buffer repeats the beat returned before it).

**Why this shape.** The smallest "select what is fetched" unit; it may merge, stall or
change addresses, never drop, add or reorder.

**Timing.** Combinational; one register holds the previous address.

## mc_rd_track

**What it does.** Remembers the return slot of every RD in issue order and labels each read
beat the DRAM returns with the slot at the FIFO's head.

**Why this shape.** DRAM returns data in command order a fixed time after each RD, as in
LiteDRAM and UberDDR3, so the controller needs no latency counter.

**Timing.** Combinational.

## mc_rd_pass

**What it does.** The read slot's baseline: every beat goes to the return buffer unchanged.

**Why this shape.** The pass-through a read-side unit is compared against.

**Timing.** Combinational.

## mc_rd_mask

**What it does.** The read slot's reference unit: clears the low K bits of every 16-bit
element of each beat, K = `cfg[4:0]`.

**Why this shape.** A read-path transform must take a beat whenever the DRAM sends one: one
register stage, one beat per cycle, inside the 1-12 cycle budget of published
controller-side codecs.

**Timing.** 1 cycle; one beat per cycle.

## mc_return

**What it does.** The return buffer: `RETURN_DEPTH` beats in arrival order (at least the
queue depth). A slot is taken when its request enters the queue, its beat written when the
DRAM returns it, and slots go to the user strictly in arrival order once the queue retires
them; a reused slot repeats the beat returned before it.

**Why this shape.** A reorder buffer, written at any slot, read only at the head. Being
separate from the window means a slow user fills this buffer, not the scheduler's window
(the first version's weak spot: at small depths the window filled with data waiting for
the user and refresh was not hidden).

**Timing.** 3 cycles from a retire to `rsp_valid`; one beat per cycle while the user takes
them.

## mc_counters

**What it does.** Counts row hits, misses and conflicts (by each request's first command),
commands by type, queue occupancy (sum and maximum), refresh blocking, user-port stalls,
picks found illegal at issue (always zero) and row picks that yielded.

**Why this shape.** The harness's counters live in the harness, never in the controller
or a unit: `mc_bench_top` and `mc_sim_top` hold them, observing `mc_top`'s event port, so
the controller's cost does not include them.

**Timing.** An event in cycle t is counted from t+1.

## mc_front

**What it does.** The request side: `mc_split`, the request slot, `mc_addr_map`,
`mc_queue`. Structural.

**Why this shape.** The request slot sees every transaction before the scheduler does.

**Timing.** 2 cycles from request to waiting entry, plus the slot's latency.

## mc_scheduler

**What it does.** The deciding side: `mc_hits`, `mc_policy`, `mc_sched`. Structural.

**Why this shape.** Everything stage P needs, beside it.

**Timing.** Picks registered for the next cycle.

## mc_dram

**What it does.** The DRAM side: `mc_banks`, `mc_chan`, `mc_refresh`, `mc_cmd`.
Structural.

**Why this shape.** The state stage I checks against, and the predictions stage P reads.

**Timing.** Picks issue in the cycle after they were made.

## mc_core

**What it does.** The command pipeline: `mc_scheduler` and `mc_dram`. Structural.

**Why this shape.** Stage P and stage I with the state between them.

**Timing.** Decision latency 1 cycle (FR-FCFS), 2 (FCFS).

## mc_back

**What it does.** The read side: `mc_rd_track`, the read slot, `mc_return`. Structural.

**Why this shape.** The read slot sits between the DRAM and the return buffer, where data
arrive in issue order and cannot be held back.

**Timing.** DRAM beat to response: 4 cycles (done, retire, buffer read, FIFO) plus the
slot's latency, when the beat is the oldest.

## mc_top

**What it does.** The model controller: `mc_front`, `mc_core`, `mc_back`, with the
memory-path request/response interface on the user side, the DRAM command and read-data
buses on the other, and an event port for the counters.

**Why this shape.** Structural. Idle latency is 3 + (DRAM latency) + 4 cycles plus the read
slot's latency (one more under FCFS), the DRAM part being exactly Ramulator's `nCL + nBL`
(+ `nRCD`, + `nRP`) (`model/latency.py`, checked by `sim/test_mc_top.py::idle_latency`).

**Timing.** See above.

## mc_bench_top

**What it does.** `mc_top` with the harness's counters, for testbenches that drive the
user port directly. Structural.

**Why this shape.** The controller alone, observed.

**Timing.** As `mc_top`.

## mc_port

**What it does.** Simulation only: at most `PORT_LIMIT` requests outstanding at the port
(accepted, last beat not yet returned) and every response beat held `PORT_DELAY` cycles,
both off by default.

**Why this shape.** The card's port holds 17 requests at most (measured) and its platform
path adds about 165 ns (profile): a study can put both in front of the controller to
separate them from the controller's own behaviour.

**Timing.** Requests combinational; responses `PORT_DELAY` cycles.

## mc_sim_top

**What it does.** A memory-path unit in front of `mc_port` and `mc_top`, with the
counters; the DRAM buses go to the Python device model in the testbench.

**Why this shape.** A unit written for the memory-path harness sees the same interface here
and runs unchanged.

**Timing.** As the unit plus `mc_port` plus `mc_top`.
