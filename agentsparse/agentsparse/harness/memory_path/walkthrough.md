# Memory-path harness walkthrough

The harness is a kernel with three layers: the **unit** (what a study supplies; here the
baseline `mp_passthrough` and the examples `mp_index_gather`, `mp_zip2` (several streams)
and `mp_dup` (an expanding unit)), the **datapath** around it
(read adapter, consumer, drain writer, checksum), and the **control** side (registers,
side table, job state, counters). The kernel top is generated and only wires them. Every
module with behaviour names one golden function in `model/` and has its own testbench in
`tb/<module>/`.

```
 host (AXI-Lite) ──> mp_control ── start/cfg ──> mp_unit_select ──> unit k
                         ^  side table <── tbl_addr ──────────────────┘ │
                         |                                               │ req / rsp / out
 counters <── events ────┤                                               v
                         └────────────── mp_datapath: mp_rd_adapter ── AXI read ──> HBM
                                                      mp_consumer ─> mp_drain ── AXI write
                                                      mp_checksum
```

## mp_passthrough

**What it does.** The baseline: reads `cfg_len` beats from `cfg_base` in the longest legal
requests (at most `MAX_BURST` beats, never across a 4 KiB page) and forwards every beat
unchanged, `OUT_BEATS` read beats to an output beat (through the library's `asp_width`, a
wire at the default 1), raising `out_last` on the last one and pulsing `done` after it.

**Why this shape.** It is the reference every unit is divided by: the best the port does
with sequential maximum-length requests. Responses go straight to the output (`rsp_ready
= out_ready` at `OUT_BEATS = 1`), so the baseline adds no buffering of its own; its throughput is the
memory's and the consumer's.

**Timing.** First request 1 cycle after `start`; then one request per cycle while the
adapter accepts; a response beat leaves combinationally (`OUT_BEATS` > 1: one cycle after
the beat that completes an output beat); `done` 1 cycle after the last output beat.

## mp_dup

**What it does.** The expanding example: reads `cfg_len` beats like the pass-through and
emits each one twice, `x0 x0 x1 x1 ...`, as `OUT_BEATS`-lane output beats (`{x, x}` at
`OUT_BEATS = 2`).

**Why this shape.** It is the smallest unit whose output volume exceeds what it reads, so
it shows the output-width limit and its removal: with a one-beat consumer it can use at
most half of the port (two output beats per beat read), with a two-beat consumer the
memory is the limit again. Each response becomes the pair `{x, x}` and `asp_width` re-cuts
pairs into output beats (serialises at 1, wires at 2, packs at 4).

**Timing.** First request 1 cycle after `start`; `OUT_BEATS = 1`: a beat leaves
combinationally, twice; 2: combinationally; 4: 1 cycle after the second beat of a pair of
pairs.

## mp_zip_issue

**What it does.** The request side of `mp_zip2`: stream `s` reads `cfg_len` beats from
`cfg_base + s * stride` pages in maximum-length sequential requests on tag `s`. The streams
take turns; a stream issues only while its beats requested and not yet released by its
FIFO, plus the new request, stay within its credit limit.

**Why this shape.** Credits are what make a multi-stream unit safe: the responses of all
tags share one response stream, so a stream whose buffer was full would block the others'
responses behind it, and a unit waiting for those would deadlock. With credits every
response has room the moment it arrives, so the unit's `rsp_ready` never falls. Each
stream's next request length is registered (a stream that just issued sits out one cycle,
the others take their turn), which keeps the address arithmetic off the issue path.

**Timing.** First request 3 cycles after `start` (stream state, request length, request
register); then up to one request per cycle, one per stream every 2 cycles.

## mp_zip2

**What it does.** The multi-stream example and the reference for units that read several
streams: reads 2 regions (or 1, or 4: `cfg_user[1:0]`) as streams on their own tags and
emits their beats interleaved, `a0 b0 a1 b1 ...`, `OUT_BEATS` beats to an output beat
(`{b0, a0}` at 2). A small gather FIFO per stream (`asp_fifo`, `ZIP_FIFO_DEPTH` beats)
absorbs the skew between streams; `cfg_user[15:8]` caps each stream's credit (0 = the
FIFO depth) and `cfg_user[31:16]` spaces the regions in pages.

**Why this shape.** Responses of different tags interleave in any order (even within a
request), each tag staying in order; routing a response by `rsp_tag` into its stream's FIFO
turns that into per-stream order, and an output beat waits until every stream it needs has
a head. The credit (`mp_zip_issue`) is what the FIFO depth buys: a stream keeps at most
its credit in flight, so a deep FIFO hides a long round trip and a shallow one caps the
stream's rate at credit / round trip (the sizing rule in the README). The output is
registered so the FIFO read and the lane multiplexer stay out of the consumer's timing.

**Timing.** A beat is at its FIFO head 1 cycle after its response; an output beat is in
the output register 1 cycle after its last head arrives; one output beat per cycle.

## mp_index_prefetch

**What it does.** The front end of the index gather: reads the index list from the side
table in list order and turns each index into its block's byte address and a page-start
flag, queued in an 8-entry FIFO.

**Why this shape.** The side table has a 1-cycle read, and the address needs a shift and
a 64-bit add; registering the table word before the arithmetic keeps the table's read
out of the arithmetic. The add is split over two cycles: the shift and the low 32 bits
(`cfg_base` low half plus the offset's low half, carry kept) in one stage, the high 32
bits plus that carry on the way into the FIFO. In the ASAP7 flow an adder maps to a
ripple chain of full adders, and the shift followed by the whole 64-bit add in one cycle
missed 300 MHz at the slow corner (-457 ps after routing); half the chain per cycle
meets. Reads are issued only while the FIFO has room for every word already on its way
(at most 4), so nothing is ever dropped and no back-pressure reaches the table. An
`active` flag set by `start` gates the reads: a host that writes `LEN` before `START`
cannot start a read early.

**Timing.** 4 cycles from a table read to the entry at the FIFO head (read, capture,
offset and low half, high half into the FIFO); the first read is 1 cycle after `start`,
so the first entry is at the head 5 cycles after it (`model/index_gather.py::
prefetch_head_cycles`, checked by the testbench); thereafter one entry per cycle.

## mp_index_gather

**What it does.** The open example unit: fetches the blocks named by the host's index
list and forwards them in list order. A block is `2**cfg_user[3:0]` beats. With
`cfg_user[4]` set, an index that equals its predecessor + 1 joins the predecessor's
request while the request stays within `MAX_BURST` beats and the block does not start a
page.

**Why this shape.** One request per block is the natural gather; coalescing adjacent
indices is the cheapest way to raise beats per request, which is what the HBM port
prices (17 requests in flight over an 86-cycle round trip). A run is held in registers
(address, length, next index); the head of the prefetch FIFO either extends it or ends
it, and a run is emitted as soon as its successor is known not to join. All requests use
tag 0, so AXI's same-ID ordering returns the blocks in list order without a reorder
buffer.

**Timing.** First request 5 cycles after `start` (prefetch 4, run 1); a run of m blocks is
emitted one cycle after the block that ends it is at the FIFO head; response beats leave
combinationally.

## mp_rd_adapter

**What it does.** Turns each request into one AXI4 INCR read burst (`ARID = tag`), holds
at most `MAX_OUTSTANDING` bursts in flight, and buffers read beats in a FIFO on their way
back as responses.

**Why this shape.** The AR channel is registered (one request per cycle when the memory
accepts). Credits count bursts from issue to last beat, so the cap holds even for the burst
waiting in the AR register; `occupancy` counts bursts the memory has accepted, the same
quantity the memory model reports, which makes it comparable. `RREADY` is the FIFO's room
and never the unit's ready, so the unit's logic is not on the memory's timing path.

**Timing.** Request accepted to `ARVALID`: 1 cycle. `RVALID` to `rsp_valid`: 1 cycle.

## mp_consumer

**What it does.** Accepts the unit's `OUT_W`-bit output in one of three modes: **sink**
(always ready), **drain** (ready while the drain buffer has room; beats go to `mp_drain`) and
**throttled** (ready is bit 0 of a 32-bit pattern loaded at start and rotated right every
job cycle, to model a narrower consumer).

**Why this shape.** The consumer is part of a unit's contract (a unit that is fast only
behind an ideal consumer is not fast). A rotating pattern gives any duty cycle with a
period of 32 and is exactly reproducible in the golden model.

**Timing.** Combinational: ready follows the mode, the pattern register or the drain's
room in the same cycle.

## mp_drain

**What it does.** In drain mode, buffers the output stream and writes it to `out_base` in
order, in `MAX_BURST`-beat bursts plus one shorter final burst once the job's last beat is
buffered, so the host can compare every byte with the golden model.

**Why this shape.** Full bursts from a page-aligned base never cross a page, so the drain
needs no page logic. The drain shares the AXI master with the reads, so drain-mode
throughput is a correctness path, not a measurement: measure in sink mode.

**Timing.** A burst's AW is issued 1 cycle after its beats are buffered; its W beats
follow, one per cycle while `WREADY`; `idle` once every burst is acknowledged.

## mp_checksum

**What it does.** Folds every accepted output beat (`OUT_W` bits) to 32 bits (XOR of its
words) and keeps
two running sums, `s1 += fold` and `s2 += s1`; the checksum is `{s2, s1}`.

**Why this shape.** Sink mode has no copy of the output, so correctness there rests on the
checksum; `s2` weights each beat by its position, so reordered beats (the failure a
gather is most likely to have) change it. The fold is registered before the adders to
keep a 512-bit XOR tree and a 32-bit add out of one cycle.

**Timing.** 2 cycles from an accepted beat to the updated checksum; `idle` when no beat is
in the pipeline.

## mp_counters

**What it does.** Ten 64-bit counters (`model/config.py::COUNTERS`): busy cycles,
requests, beats requested, beats delivered, request stalls (`req_valid && !req_ready`),
response stalls, output beats, output stalls, and the sum and maximum of the outstanding
requests. They clear on start and count only while the job runs.

**Why this shape.** The counters live in the wrapper, never in the unit, so every unit is
measured the same way. `port_efficiency = beats delivered / busy cycles` and
`beats_per_request = beats delivered / requests` come straight from them.

Every input (events, `clear`, `run`) is registered once before it is added, so each
64-bit add starts at a register. Added straight from its input, the occupancy sum
followed the unit's and the adapter's logic into a 64-bit ripple chain and missed
300 MHz before layout (-351 ps at TT); with the inputs registered it is a
register-to-register path. Because `clear` and `run` are delayed with the events, the
counters run one cycle behind and end with the same values: the last event of a job is
added in the cycle after `run` falls, long before the host can read it.

`clear` and `run` act on the adder's operands, not on the flip-flops' reset and enable
pins: next = (held value, zero on clear) + (increment, zero unless counting). Written as
"clear ? 0 : ...", synthesis put the registered clear on the synchronous reset of all
640 counter bits (1,280 in the operator kernel, which has two counter sets); placement
routed that net through a global buffer, and it was the kernel's slowest path (+0.050 ns
at 300 MHz out of context). The two forms are formally equivalent (yosys
`equiv_induct`).

**Timing.** An event in cycle t is in the counters from cycle t+2
(`model/counters.py::visible`).

## mp_csr

**What it does.** The AXI-Lite register file (`model/csr.py`): job configuration, consumer
mode and pattern, unit select, side-table loading (address register plus an
auto-incrementing data register), status, magic and geometry, counters and checksum.

**Why this shape.** One transaction per channel and full-word writes keep the slave small;
the map is defined once in Python and used by the RTL testbench, the simulation
environment and the card host. A `SCRATCH` register lets the host check its own register
path with a value that has bit 31 set (a past host bug corrupted exactly those).

**Timing.** A write takes effect 1 cycle after both AW and W are accepted; a read returns
1 cycle after AR.

## mp_control

**What it does.** The control side of the wrapper: a 2-stage reset synchronizer, `mp_csr`,
the side table (`asp_ram_sdp`, 4096 x 32 bits), the job state and `mp_counters`. A job
runs from the start pulse to the unit's `done`; the kernel is busy until the drain and the
checksum are idle as well; a start while busy is ignored.

**Why this shape.** `done` is an explicit pulse from the unit, so the wrapper never has to
infer the end of a job from idle-looking pipelines. The counting window is exactly the
run window, which is what makes the counters a function of the unit and the memory.

**Timing.** `START` write to unit start: 1 cycle. Unit `done` to `run` low: 1 cycle.

## mp_datapath

**What it does.** Structural: wires `mp_rd_adapter`, `mp_consumer`, `mp_drain` (behind an
`asp_width` that serialises `OUT_W` output beats into read-width beats for the write-back)
and `mp_checksum` between the unit-side streams and the AXI master.

**Timing.** As its children (request to ARVALID 1 cycle, RVALID to response 1 cycle,
combinational consumer, 2-cycle checksum).

## mp_unit_select

**What it does.** Connects one of the kernel's units to the wrapper, chosen by
`UNIT_SEL`: the selected unit's outputs pass through and only it sees start, ready and
responses. An out-of-range select picks unit 0 (the baseline).

**Why this shape.** The baseline and the unit then share one wrapper instance, one
memory port and one bitstream, so their comparison has nothing else that differs.

**Timing.** Combinational.

## Kernel top (generated)

`kernel.py::generate_top` writes `gen/<kernel>.sv`: the Vitis RTL-kernel ports with literal
widths (the IP packager cannot evaluate macros there, so the file checks them against
`mp_params.svh` at elaboration), and instances of `mp_control`, `mp_datapath`,
`mp_unit_select` and the units. The same file is the cocotb toplevel, so simulation and
the card run identical RTL.
