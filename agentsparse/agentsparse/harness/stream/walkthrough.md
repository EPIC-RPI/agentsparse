# Stream harness walkthrough

The harness has three layers: the **unit** (what a study supplies; here the baseline
`st_passthrough` and the reference unit `st_rle`), the **wrapper** `st_wrap` that only
watches the unit's two streams and keeps the job state, counters and checksum, and, for the
card, the **feed** `st_mp_feed` that places a stream unit in the memory-path kernel. The
simulation top `st_top` and the kernel slots `st_slot_<unit>` are generated and only wire.

```
 source (testbench) ── in_* ──> unit ── out_* ──> consumer (testbench)
                         │                 │
                         └──── st_wrap ────┘   counters, checksum, run/done

 memory-path kernel:  mp_rd_adapter ─ rsp ─> st_mp_feed: mp_passthrough ─> asp_width ─> unit
                      mp_consumer / drain <─ out ─ asp_width <─────────────────────────┘
```

## st_passthrough

**What it does.** The baseline: every input word leaves unchanged, through a registered
skid stage (an output register and a skid register), then the library's `asp_width`
re-cuts the `IN_W` words to `OUT_W` words (packing zero-fills a frame's partial last word);
when it packs, a 2-word `asp_fifo` follows.

**Why this shape.** It is the reference every unit is divided by: the same frame delivered
to the consumer at its width with nothing done to it. The skid register makes `in_ready` a
register (`!skid_valid`), so the baseline adds no combinational path from the consumer's
ready to the source and still moves one word per cycle; a unit that does better than this
on in-rate is not paying for its handshake. The FIFO is there because `asp_width` takes no
input while its packed word waits: behind a consumer that needs two cycles per word (the
stream kernel's 512-to-256-bit serialiser) the packer then loses one cycle per word, and the
baseline measured 0.65 of the port in the kernel simulation instead of 1.

**Timing.** 1 cycle from an input handshake to `out_valid` (3 when packing: the packed
word's register and the FIFO's); one word per cycle in; serialising `K` lanes takes `K` cycles per
input word. First-in to first-out at full rate: `model/passthrough.py::latency`; busy
cycles of a frame: `model/passthrough.py::cycles`.

## st_rle

**What it does.** The reference unit, a run-length encoder: consecutive equal input words
leave as one output word `{count, value}`, `value` in the low `IN_W` bits and the run
length above it (`OUT_W - IN_W` bits). A run at the largest count closes, and the next
equal word starts a new run. `out_last` rides on the frame's final run.

**Why this shape.** A codec is the typical dataflow unit: it changes the volume (here it
compresses, data dependent), its first output waits for data (latency is not a constant)
and the end of a frame needs one more output than the input word that ends it. One run is
open at a time (`have`, `val`, `cnt`) and one output register holds the word leaving;
`in_ready = !fin && out_free`: a word may close a run, and closing needs the output
register, so input waits for it (a ready-to-ready path, never valid on ready). After
`in_last` the unit stops taking input for one cycle (`fin`) to emit the last run.

**Timing.** One input word per cycle while the output register drains. A run leaves 1
cycle after the word that ends it is taken; the frame's last run 2 cycles after `in_last`.

## st_counters

**What it does.** The job state and the six counters: `start` clears them and begins a job,
the output handshake with `out_last` ends it (`run` falls, `done` pulses the next cycle).
While running it counts busy cycles, input and output handshakes, input stalls
(`in_valid && !in_ready`), output stalls (`out_valid && !out_ready`) and the cycles from
the first input handshake to the first output handshake.

**Why this shape.** The counters are the harness's measurement: they live in the wrapper,
never in the unit, so every unit is measured the same way. The latency counter needs only
two flags (an input has been taken, an output has left). Counters are one packed vector
with one reset value (yosys refuses `'{default: '0}` patterns).

**Timing.** An event in cycle t shows in the counters from cycle t+1; `done` the cycle after
the `out_last` handshake, when every counter is final.

## st_checksum

**What it does.** Folds each accepted output word to 32 bits (XOR of its 32-bit chunks,
the word zero-extended to whole chunks) and keeps two running sums, `s1 += fold`,
`s2 += s1`; the checksum is `{s2, s1}`.

**Why this shape.** The same order-sensitive Fletcher form as the memory-path harness, so a
stream unit's output is judged on the card without copying it back. Any `OUT_W` works.

**Timing.** 1 cycle from an accepted word to the updated checksum (final with `done`).

## st_wrap

**What it does.** Structural: watches the unit's input handshake and output stream (it
drives none of them) and wires `st_counters` and `st_checksum`.

**Why this shape.** Observation only means the wrapper cannot change the unit's behaviour:
the unit sees exactly the source and the consumer.

**Timing.** As its children.

## st_mp_feed

**What it does.** Places a stream unit in the memory-path kernel: an `mp_passthrough`
(instantiated, not copied) reads `cfg_len` beats with maximum-length requests, an
`asp_width` re-cuts the beats into the unit's `IN_W` input frame (`in_last` on the last
word of the last beat), a second `asp_width` re-cuts the unit's `OUT_W` output into read
beats for the kernel's consumer, and `done` pulses after the kernel's `out_last`
handshake (at once for an empty job).

**Why this shape.** Every piece already exists and is measured on the card: the read path,
the consumer, the drain and the counters are the memory-path harness's, so a stream unit's
kernel needs only this adapter and a generated slot, and the memory-path simulation and
host run it with one job builder (`host/protocol.py::slot_job`). The memory-path counters
then read: `beats_delivered` = input beats in read beats, `out_beats` = output in read
beats, `rsp_stall_cycles` = the unit holding the feed back.

**Timing.** As `mp_passthrough` plus the re-cuts (serialising: combinational; packing:
1 cycle each); `done` 1 cycle after the `out_last` handshake.

## st_source

**What it does.** The card's traffic source: in the two cycles after `start` it reads the
job's frame length (side-table word 0) and offer pattern (word 1), then passes the read
beats on, starting a new offer only in cycles whose pattern bit is set (pattern rotated
right every cycle; 0 = every cycle). An offer that was not taken stays open.

**Why this shape.** The simulation harness has a gapped source; on the card the data come
from HBM, so the gap is applied to the beats on their way in, with the same rule as
`model/traffic.py` (the pattern decides when an offer may start, never withdraws one). The
side table carries the settings because it is already host-written per job and the
memory-path register map cannot grow.

**Timing.** Combinational on the beats; no beat passes until the table is read (2 cycles).

## st_frames

**What it does.** Ends an input frame every `frame_beats` beats (and on the job's last),
counts input and output frames to recognise the job's final unit word (`job_last`), and
re-cuts each output frame into read beats with `out_last` only on the final frame.

**Why this shape.** Several frames per job measure a unit's steady state across frame
boundaries without one job per frame. The final word is known from counts, never from
`cfg_len` arithmetic: it is the output frame whose input frame was the last one
(`in_done`, and output frames = input frames). When the re-cut packs, the word leaves a
cycle after the unit's word, so the final flag is registered (`final_q`); otherwise the
re-cut shows the unit's word itself and `job_last` applies directly.

**Timing.** The re-cut: combinational when serialising or equal, 1 cycle when packing;
`done` 1 cycle after the kernel's `out_last` handshake.

## st_axil_rd

**What it does.** Splits the kernel's AXI-Lite read channels: a read at or above 0xC00 is
answered from the selected slot's status (magic "STR1", the counter count, the six
unit-side counters, the unit's output checksum); every other read goes to the memory-path
registers, and every write too.

**Why this shape.** The memory-path register map is fixed and the unit-side counters,
first-in to first-out latency among them, live in the slot; a read-only window on the
read channels only adds them without touching the memory-path control. One read is in
flight at a time (the host's AXI-Lite master does one), and the split blocks a window read
while a forwarded read is outstanding and the other way round.

**Timing.** A window read returns 1 cycle after its AR is accepted; a forwarded read is the
memory-path registers' timing.
