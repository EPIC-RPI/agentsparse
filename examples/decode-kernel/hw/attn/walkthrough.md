# Walkthrough: attn_k (the attention unit at the decode kernel's boundary)

One section per module, headed by its name (contract *hardware-style.md*, rule G4). The
first three sections are this study's: the top and the two modules of the adapter. The
rest is the walkthrough of the attention unit `op_spa`, brought in unchanged with its RTL
from an earlier attention study of this project at 501ad12 (`PROVENANCE.md`). Its text was written at the
base point `D = 128`; this study's base point is `D = 64` (`model/config.py`), where its
own "at D = 64" remarks apply (a query is 2 beats, a raw page 65, the output 17 beats a
query).

```
attn_k                      the kernel-boundary top (wiring only)
├── ak_gtap                 input frames to op_spa; one owed-frame flag per frame
├── u_owed (asp_fifo)       the owed-frame flags, AK_DEPTH entries
├── op_spa                  the attention unit, unchanged (tree below, in its own section)
└── ak_fill                 one output frame per flag: op_spa's frame, or one zero beat
```

## attn_k

**What it does.** The attention unit as one task of the decode kernel. Frames come in on
`in`, the kernel's stream S22: a 64-byte descriptor and `G_Q` int8 queries, built by
`d_qkv`. Requests go out on `req` (S23) and responses come back on `rsp` (S24): the
kernel's request loop through `attn_rmux` to a memory task. Output frames leave on `out`
(S27) for `d_anorm`. `op_spa` computes `attend_frame` per frame. The adapter around it
gives every input frame exactly one output frame, which the kernel's error rule asks of
every unit (decode-kernel contract 3.9, K1): `op_spa` writes nothing for a frame with
`g = 0` or of one beat.

**Why this shape.** The ports are `op_spa`'s, the operator slot's, kept on purpose. The
framework's `asp export rtl attn_k --wrap tapa` then maps them to the kernel's FIFO words
and adds the end-of-call word, and the operator harness simulates the unit against the
card's memory model, both without new framework code. Under the kernel's address rule
(contract C10) the port of every request is in address bits 30:28 of the descriptor's
bases. The operand table entry 1 is then `{0, 2^31}`, so the unit adds nothing and its
image-bound check passes every frame. A per-port bound is the request loop's to keep
(`boundary.md`, item 4). The memory model of the unit bench answers only the addresses its
images hold.

**Timing.** `op_spa`'s. The adapter adds no cycle: `ak_gtap` and `ak_fill` are
combinational on the data path, and the flag goes through a FIFO of one cycle's latency,
which the frame's own load (2 cycles to `job_start` after its last beat) covers. `done`
comes one cycle after `op_spa`'s, and later only while a filler frame is still owed. No
path runs from an input port to an output port: each faces a TAPA FIFO in the kernel.

## ak_gtap

**What it does.** Passes the input beats to `op_spa` unchanged. With each frame's last
beat it pushes one flag into the owed-frame queue. The flag is 1 when the frame has one
beat, or when its descriptor's `g` byte (byte 33, in the second beat) is 0: the two cases
where `op_spa` writes no output words (its contract section 5; `frame_check` returns
`"g=0"`, and a one-beat frame's descriptor reads as zeros past the first beat). The flag
is 0 otherwise. No beat passes while the queue is full.

**Why this shape.** The only thing the output side must know is whether a frame produces
an output frame. That depends on the descriptor's `g` and the frame's length, and both are
seen as the beats pass. A three-state position counter (first beat, second beat, later)
and one register for "g is 0" are all the state this needs, against the 100 lines of the
unit's own domain check (`spa_check`). Holding the beats when the queue is full keeps
the queue bounded. Every beat waits, not only a frame's last one, so that `in_ready`
depends on no input port. The first version held only the last beat, which made `in_last`
reach `in_ready` in one gate: a path from port to port that cannot meet 300 MHz when
both ends face the kernel's FIFOs. The timed synthesis `504eb5` failed on it (WNS
-0.527 ns, the study's design log). A full queue now also stops a frame's first beats, which
costs nothing: the queue fills only with frames whose output is still owed. `op_spa` loads frames of `g = 0` at once (they start no job), so
without this hold a run of them could get arbitrarily far ahead of the output.

**Timing.** Combinational: a beat passes in the cycle it is offered (`u_valid` is
`in_valid` and `in_ready` is `u_ready`, both gated by `f_room`). The flag is pushed in the
cycle of the last beat's handshake.

## ak_fill

**What it does.** Pops one flag per output frame, in order. For a flag of 0 it passes
`op_spa`'s next output frame beat for beat and pops the flag with its last beat. For a flag
of 1 it writes one zero beat with `last` and pops. `d_anorm` therefore reads one frame for
every frame `d_qkv` sent. A filler frame has the wrong length, which is status 8 at
`d_anorm`, a framing error, and only a defect in `d_qkv` makes one. It holds `op_spa`'s
`done` while a frame is still owed, so the TAPA wrap's end-of-call word and `ap_done`
never come before the last filler beat.

**Why this shape.** The output frames come in the input frames' order: `op_spa` keeps it,
and frames it answers with nothing are simply absent from its stream. A queue of one bit
per frame is enough to put the missing frames back in place. The `done` hold is needed
because a call whose last frame has `g = 0` would otherwise end with that frame's filler
beat still waiting for `out_ready` (`ak_fill`'s bench ends every call on two filler
frames for this reason). `done` is registered. The first version formed it from the
queue's push in the same cycle, which put `in_valid` one gate from `done`: the second
port-to-port path of synthesis `504eb5`. `AK_FILL = 0` exists only for the declared negative control
`nc-no-fill`: it drops the filler, and the benches must fail.

**Timing.** Combinational on the beats: `out_valid` is `op_spa`'s `out_valid` while a flag
of 0 heads the queue, and 1 while a flag of 1 does. `done` comes in the cycle of `op_spa`'s
done at the earliest, or in the cycle after the last owed frame has left (one register,
`pend_q`).

# The attention unit `op_spa` (brought in unchanged)

One section per module, headed by its name (contract *hardware-style.md*, rule G4), read
beside `model/op_spa.py` (one golden function per module) and the injector's
*units/spa_frame.py* (the formats and *attend_frame*, imported unchanged through
`model/spa_ref.py`). Phase 1 had no hardware; this is phase 2 (contract, phase-2 revision).

**The unit in one paragraph.** One input frame is one decode step of one KV head: a 64-byte
descriptor and `g <= G_MAX` int8 queries. If the frame is *ranked* (more candidate pages than
the first tier holds), the engine reads every candidate's int8 centroid and scores it
against the summed queries, finds the tier thresholds by a radix select, and lists the
selected pages in ascending order with their key and value bits. It then fetches, in the
order of the golden trace, the sink page, every selected page's header, key planes and
value planes, and the tail's raw pages; dequantizes every key, scores it against each
query, keeps the page's maximum logit, rescales the running sums when the reference
rises, weights every value by `e sv` and accumulates. It returns per query 128 int64
`acc` and one int64 `den` (33 beats). Two frames in flight since 2026-11-24 (`FLIGHT = 2`:
the next frame's load, centroids and selection while this one is fetched and accumulated;
`FLIGHT = 1`: one frame at a time); the dense mode (descriptor flag or `cfg_user[0]`) reads
every candidate at 8 bits without ranking.

```
op_spa                      the operator-slot top
├── spa_front               the front register: frame load, descriptor decode, call done
│   └── spa_check           the descriptor against the unit's domain (refusals)
├── spa_frames              the back register; moves frames from the front to the back stage
├── spa_qbuf                two frames' queries (asp_ram_sdp), q_sum
├── spa_cent                R1: centroid scores (asp_mac_lanes, asp_adder_tree)
├── spa_scores              two frames' score halves (asp_ram_sdp), the front frame's thresholds
│   └── spa_bounds          per-tier mode and threshold
│       └── spa_select      k-th largest scores of two boundaries, shared radix passes (asp_histogram, asp_kth_scan)
├── spa_rank                the back frame's classification scan, ascending page list
├── spa_cfetch              the front frame's centroid fetch commands, in chunks
├── spa_pfetch              the back frame's fetch commands: sink, pages, tail, end
├── spa_sched               the two command sources on one port (asp_burst_cut), segments
├── spa_route               segment queue (asp_fifo), response decode (spill_register)
├── spa_planes (keys)       token assembly from planes or raw beats (asp_ram_sdp)
├── spa_dot                 dequant lanes (spa_deq), MAC groups (asp_mac_lanes, PIPE 1), logits
├── u_vbuf (asp_fifo)        the value side's beats (VBUF), so the stream does not wait for it
├── spa_planes (values)
├── spa_smax                the online softmax (wiring of its three units)
│   ├── spa_smax_ybuf       logit buffer, entry maxima, candidate queue (asp_ram_sdp, asp_fifo)
│   ├── spa_smax_ref        the reference and the rescale decision
│   └── spa_smax_wpipe      weights: LOGIT, TABLE, WEIGHT (spa_exp_rom)
├── spa_vacc                the value sums (wiring of its three units)
│   ├── spa_vseq            tokens to accumulator operations, read-out and clear passes
│   ├── spa_vmul            value products (spa_deq lanes)
│   └── spa_vrf             rotating accumulator rows and den
└── spa_out                 output beats
```

Where a frame spends its cycles (one frame at a time): the input frame (`2 + 4 g` beats);
R1 (`4 n_cand` centroid beats, at the port's pace); the selection (per two distinct tier
boundaries inside the candidates, found together since revision n2, `SCORE_W / RADIX_W`
radix passes of `n_cand + 2^RADIX_W + 8` cycles, then the classification, one candidate a
cycle, overlapped with the first fetches; since the second revision the first pass reads no RAM, its
histograms counted during R1); R2 (the fetched
beats at the port's pace, or `D / LANES = 4` cycles per key token and `D / VLANES = 4`
cycles per value token when that is slower: pages below 8 bits are compute-bound at
`LANES = 32`); the read-out (`33 g` beats). The measured per-frame cycles are records
(`verdict.md`, phase 2). Since the two-frame revision (2026-11-24, `FLIGHT = 2`) two frames
are in flight: the next frame's input, R1 and selection run in the *front stage* while
this frame's fetches, sides and read-out run in the *back stage* (sections `spa_frames`,
`spa_sched`); with `FLIGHT = 1` and `CENT_CHUNK = 0` the engine runs one frame at a time in
the request order of the golden trace. Since the second revision (2026-11-23) the value side's beats pass a buffer of
`VBUF` beats after the router, so in R2 the key side of page `p + 1` runs while the value
side works on page `p`; before it the one in-order response stream waited for the value
side, and the two sides of a frame were busy together in under 1 % of R2's cycles (the
phase probe, `tb/op_spa/phases.py`, the study's design log).

## spa_rl

**What it does.** One lane, combinational: the level product `rl = (hi - lo) L`, `L` the
stored byte's retained bits plus the pad.

**Why this shape.** The 8 x 8 product in front of the divide made one dequantizer lane 21
logic levels deep (WNS -1.7 ns at 300 MHz, the study's design log 2026-11-23); `spa_dot` forms
the product before a register and `spa_deq` finishes the key after it.

**Timing.** Combinational (0 cycles).

## spa_deq

**What it does.** One lane, combinational: the int8 operand a stored byte stands for when
`2 np` of its bits were read. Raw bytes (sink and tail pages) are int8. Page-local key
levels: the retained bits plus the pad give `L`, and the key is `lo + floor((2 r L + 255) /
510)` with `r = hi - lo`, from the product `rl = r L` of `spa_rl`. Truncated codes: the retained bits of a two's-complement or
sign-magnitude byte, with the pad (`floor(PAD_PCT (2^k - 1) / 100)`: 1, 7, 31) in the `k`
dropped bits.

**Why this shape.** The divide by 510 is `floor((r L + 127) / 255)`, and for `x < 65535`
`floor(x / 255) = (x + 1 + ((x + 1) >> 8)) >> 8`: two adders and two shifts instead of a
divider or a reciprocal multiplier. The testbench checks it on every `(r, L)` pair. The
same lane serves keys (`spa_dot`) and values (`spa_vmul`, without levels).

**Timing.** Combinational (0 cycles); its consumers register its output.

## spa_front

**What it does.** The front register. Takes the call's frames one at a time from the input
stream when `spa_frames` allows it (`load_ok`): beats 0 and 1 are the descriptor
(*spa_frame.DESC_FIELDS*), then the query beats up to `in_last`, handed to `spa_qbuf` with
their slot (`q_valid`, `q_slot`, `q_data`). Decodes every field the engine reads (region
bases, `page_first`, `n_cand`, `n_tail`, *kappa_q*, `kf`, `g`, the flags, the tiers as
plane counts and page counts with entries past `n_tiers` zero, `job_qen`: the queries
below `g`). It asks `spa_check` whether the frame is inside the unit's domain, pulses
`job_start` and holds the frame (`job_held`) until `spa_frames` frees it (`job_free`: the
frame is in the back register and its selection is done). After the call's last frame it
waits for `idle` (no frame left in the engine) and pulses `done`. A refused frame starts a
job with no candidates, no sink and no tail, so the engine reads nothing and returns `33
min(g, G_MAX)` beats of zero words; a frame with `g = 0` starts no job at all (no reads,
no beats) and counts as loaded (amendment 2026-11-23: before it, `g = 0` reached
`spa_vacc` as an end marker with no rows to read out, `spa_out` never pulsed `done`, and
the call hung; a review).

**Why this shape.** Every block of the front stage (`spa_cent`, `spa_scores`,
`spa_cfetch`) reads the frame as static wires from this register; the back stage reads
`spa_frames`' copy. Until the two-frame revision this register held the frame until its last
output beat, so frames did not overlap; now it is free as soon as the frame is in the
back register and selected, and the next frame loads while this one is fetched and
accumulated. `ranked` is decided here once: not dense and `n_cand` above the first
tier's count. Refusing by turning the frame into an empty one reuses the path an empty
frame already takes (sink off, nothing selected, no tail: the end marker alone), so no
block downstream needs to know about refusals.

**Timing.** One cycle per input beat (`2 + 4 g` for a frame), one cycle for `q_sum`, one for
the check, `job_start` three cycles after the frame's last beat; the next frame's first
beat two cycles after `job_free` (with `load_ok`); `done` one cycle after `idle` once every
frame is loaded.

## spa_qbuf

**What it does.** Holds the `G_MAX x D` int8 queries of two frames for the MAC lanes of
`spa_dot`: `spa_front` hands it each query beat of the loading frame with its slot (beat
`k` of the queries, query `k / 4`, channels `32 (k mod 4)` up), which it writes into set
`w_par` (the front frame's bank, from `spa_frames`) of one 8-word *asp_ram_sdp* per query
(word `{set, c}`: the query's chunk `c` of `LANES` channels). `spa_dot` reads one chunk of
all `G_MAX` queries of set `rd_par` (the back frame's) per cycle (`rd_addr`, the data one
cycle later), queries at and past `g` as zeros (the level `rd_qen`, one bit per query;
`qen`, the loading frame's, masks `q_sum`). Since the two-frame revision the sets let the next
frame's queries arrive while `spa_dot` still reads this frame's; the RAMs are distributed
RAM either way, so the second set costs no LUT (32-deep cells held 4 words before). `q_sum`, the per-channel sum over the
queries that `spa_cent` scores centroids with, is formed as the beats arrive (query 0's
beat starts each channel's sum). Golden: *query_store*.

**Why this shape.** Split out of `spa_front` and moved into RAMs in the timing package
(2026-11-23). In both links the most congested windows were dominated by `spa_front` and
`spa_dot`: the frame's 4,096 query bits were flip-flops wired to a 4:1 chunk select in
front of 128 LUT multipliers. Now `spa_dot` receives 1,024 bits per cycle, already the
chunk it needs (it asks for the next chunk a cycle ahead), from 16 x 256-bit distributed
RAM words; the mask is an AND by a registered `qen` (loaded by `spa_front` from the
descriptor's `g` byte as it arrives), not `g` decoded through 7 levels. The RAMs are not
cleared between frames: a query past `g` keeps the old values and reads as zeros.

Since the two-frame revision (2026-11-24) a beat is written one cycle after it arrives, from a
write register per RAM (bank): each bank's enable and address are flip-flops of its own,
loaded only by its own query's beats. Before, the beat counter of `spa_front` (and one
inverter of it) was the write address of all 16 RAMs, one net to 1,184 distributed-RAM
cells (the fit's and the link's fan-out tables of *opspa5*), and the router's congested
windows of that link held this buffer. The beat is readable from two cycles after it
arrived; the first read comes long after (`job_start` is three cycles after the frame's
last beat, the first key token many more).

**Timing.** One cycle per beat written, written one cycle after it arrives; a chunk one
cycle after its address; `q_sum` complete one cycle after the last query beat, before
`spa_front` starts the job.

## spa_check

**What it does.** Decides whether a frame is inside the unit's domain (contract section 5,
amendment 2026-11-23), from the descriptor, the frame's input beat count and the image's
size (`cfg_opnd_bytes[1]`). `no_query`: `g = 0`. `reject`: `g > G_MAX`; fewer input beats
than `2 + 4 g`; `n_tiers` outside 1..4; a tier's `kb` or `vb` not 2, 4, 6 or 8; `kf <
KF_MIN`; a ranked frame with `n_cand > N_CAND_MAX`; a region base not a multiple of 32; a
region the frame may read ending past the image. The regions counted are conservative:
the candidates' centroids (ranked), every candidate's header and four planes (not only the
selected pages' planes), the sink page, the tail's raw pages.

**Why this shape.** Each of these was a way to a hang or to unspecified words: bits of 0
(planes count 0) give a zero-beat fetch whose segment never ends; `kf < KF_MIN` overflows
the left shift; more than `N_CAND_MAX` ranked candidates wrap the score RAM; a read past the
image has no golden answer. Every check is a compare on registered descriptor fields; the
six region ends (a base plus a constant multiple of a page count, by shifts and adds) are
registered before their compares so the check is not a long path.

**Timing.** One cycle (the region ends are registered); the verdict holds while the
descriptor does.

## spa_cent

**What it does.** R1: every four centroid beats (one candidate page, 32 channels a beat)
give one score `(sum_g q_g) . mu_p`, 32 MAC lanes of 10 x 8 bits accumulating the four
beats, then an adder tree.

**Why this shape.** Summing the queries first makes the score one dot product per page
instead of `g` (the sum is linear), which is the golden *centroid_score*. 32 lanes match
one beat, so the scorer runs at the port's pace and never stalls the centroid stream.

**Timing.** One beat per cycle; a score `1 + STAGES` cycles after its page's last beat
(*asp_adder_tree*, two levels per register).

## spa_select

**What it does.** For up to `LANES` boundaries `k_l` at once (two), the `k_l`-th largest
score of the frame and its tie budget `take_l` (how many scores equal to it belong to the
top `k_l`). Radix select over the score RAM: per digit of `RADIX_W` bits, most significant
first, one pass streams the scores once, and each lane counts the digit of every score
whose higher digits equal *its* prefix; each lane's *asp_kth_scan* walks its histogram
down to its `k`-th, and its `take` is the lane's next `k`. Scores are signed: the sign bit
is flipped so the unsigned order is the signed one. A lane given `k = 0` idles.

**Why this shape.** Exact top-k with ties to the lower index needs only the threshold and
the tie budget; the classification afterwards is a compare per page. The library's
histogram and scan do the counting. The passes are the cost: each streams all `n` scores
(one a cycle), and a frame of the kernel's budgets has two boundaries (the 8-bit tier's
and the 4-bit tier's). Run one after the other, the two boundaries streamed the scores
`2 (PASSES - 1)` times; in shared passes the stream is read once a pass for both, and only
the per-lane parts are doubled (a prefix, a compare, a histogram, a scan). The result of a
lane is the same as a select of its `k` alone: its histogram counts exactly the scores its
own prefix matches, whatever the other lane does, so the radix select of each `k` is
unchanged (it depends only on the multiset of scores and `k`).

`RADIX_W = 8` (revision n2): three passes of 256 bins, so two streams of the scores, not
three as with 6 bits (four passes of 64). The price is a longer scan per pass (up to 258
cycles against 66) and four times the histogram counters; at 1,024 candidates and more the
saved stream outweighs the scans. 7 bits do not divide `SCORE_W = 24`, and 12 bits would
need 4,096 bins.

The digit and the per-lane prefix match are one constant slice per pass, registered before
the histograms: a variable shift there was the critical path of the first synthesis.

The first digit's histograms are counted while the scores arrive (the second revision, 2026-11-23): each
lane's histogram takes every score `spa_rank` stores (the `h` stream: `h_clear` at the
frame's start, then `h_valid`, `h_score`), its first digit sliced into the same digit
register the passes use (the store and the passes never overlap: the next frame's store
starts after this frame's `done`, `spa_scores`). The first pass after a store then only
scans; `fresh_q` says the histograms still hold that count. A later select (a table with
more distinct boundaries than lanes) finds them cleared by its predecessor's second pass,
and streams its first pass like the others (`n + 5` cycles more). The histograms are
complete before the first scan reads them: the last score is counted two cycles after
`spa_rank` stores it, and the first scan starts at least four cycles later (`spa_scores`
leaves COLLECT, `spa_bounds` plans and starts the select).

**Timing.** A pass that streams: `n + 5` cycles of counting; every pass: the slowest lane's
scan, `(2^RADIX_W - digit) + 3` cycles; `SCORE_W / RADIX_W` passes, the first not streamed
right after a store.

## spa_bounds

**What it does.** Per tier `i` the cumulative count `C_i = n_0 + .. + n_i` decides a mode:
none (`C_i = 0`), all (`C_i >= n_cand`), or a threshold from `spa_select`. The distinct
boundaries inside `(0, n_cand)` go to `spa_select` two at a time, lowest tier first, so
both of a kernel frame's boundaries are found in one set of passes; a boundary equal to
the one before copies its result at the end.

**Why this shape.** Tier tables with empty tiers or counts past the candidates (the policy's
`4:65536`) would otherwise run selects that change nothing; uniform 4 bits needs one
boundary, the 8/4 tables (the kernel's B35, B70, B140) two, which one select finds
together. `C_i` never falls with `i`, so the boundaries that need a select are exactly the
threshold tiers whose count differs from the tier before; all modes are decided in one
cycle (PLAN), then rounds of up to two lanes run until none is pending (ROUND, SELECT),
then the copies are made in tier order (FINISH). A none or all tier keeps its `thr` and
`take` from before, as before this revision: `spa_rank` reads them only for a threshold
tier.

It passes `spa_rank`'s stored scores (`h_*`) to `spa_select`'s first-digit histograms.

**Timing.** Three cycles plus one `spa_select` (and one cycle) per two distinct boundaries
inside `(0, n_cand)`.

## spa_rank

**What it does.** The back frame's selection. A ranked frame waits for its thresholds
(`thr_ok`: `spa_frames` says the back frame's selection is done), latches `spa_scores`'
modes, thresholds and tie budgets, then scans its stored scores through `spa_scores`' read
port in ascending order: a page is in tier `i` when its score is above *thr_i*, or equal
and among the first *take_i* equal ones (tie counters per boundary), and the first such `i`
gives its key and value planes. Unranked frames give every candidate the first tier's bits
(dense: 8/8) without a score. An end marker closes the list.

**Why this shape.** The fetch order is ascending page index (the bit-exact definition: the
online softmax's floors depend on it), so the selection is emitted in that order instead of
rank order, and the scheduler never sorts. *asp_tie_select* filters against one threshold;
here a page is classified against up to four, so the four compares are written out. The
thresholds are latched (the two-frame revision) because `spa_scores` finds the next frame's
while this scan runs; the property file checks that the latched set moves only in a cycle
with `thr_ok`. Storing the scores moved to `spa_scores` (two frames, two halves).

The scan reads the next candidate while it classifies this one (the second revision, 2026-11-23): the
score RAM's address is the next index `idx_d`, so its registered read holds the next score
one cycle later, or the same one again while the page output is not free. Before, a READ
cycle sat between candidates, and at 16k tokens the scheduler waited for the scan's next
page for about a tenth of R2 (the phase probe's count of it).

The classified score is a register (`sc_q`) loaded from the RAM's registered read, so the
scan reads two ahead (revision n1, 2026-11-29): in the 1B kernel's routed design the path
from the score RAM's output (block RAM clock-to-out without its output register) through
the four compares to the page register missed 300 MHz by 0.3 ns (a project note). `LOAD`
fills `sc_q` with the first candidate while the RAM reads the second; in `CLASS` the RAM's
register holds the candidate after the classified one, and the address is `idx_q + 2` when
this one is taken, `idx_q + 1` (the same word again) when the output is not free. The cost
is one cycle per ranked frame; the scan still takes one candidate a cycle.

**Timing.** From `thr_ok` 1 cycle to latch, 1 to the first read, 1 to load the first
score, then 1 cycle per candidate while the output is free; the first page leaves while
the scan goes on and the scheduler fetches it.

## spa_frames

**What it does.** Moves frames between the two stages. The *front stage* is `spa_front`'s
register and what reads it: the frame's load, R1 (`spa_cfetch`, `spa_cent`) and its
selection (`spa_scores`). The *back stage* is this module's register (`k_frame`, the fields
the back reads) and what reads it: the scan (`spa_rank`), the page fetches (`spa_pfetch`),
both sides, the softmax, the accumulator, the output. A frame held by the front enters the
back register (`k_start` one cycle later) as soon as the back is free, even before its
selection ends; it leaves the front (`f_free`) when it is in the back and its selection is
done. While a frame is in both, `k_thr` is low until its selection is done (the scan waits)
and `cent_wait` is high until its centroid commands are all issued (its sink waits). The
back is free again at its last output beat (`k_done`). `fpar` and `kpar` name the banks
(query sets in `spa_qbuf`, score halves in `spa_scores`) of the front and back frames:
`fpar` flips when a frame leaves the front, the back takes the front's at its load. With
`FLIGHT = 2` the front loads the next frame as soon as it is free (`load_ok`); with
`FLIGHT = 1` only when the back is free too, which is one frame at a time. Golden:
*frame_stages* (*FrameStages*, the same rules in Python).

**Why this shape.** The design written on 2026-11-23 (the study's design log) asked for two
frames in flight: the next frame's load, R1 and selection under this frame's fetches and
accumulation. Every block reads its frame as static wires, so the frame cannot move; two
registers, one per stage, keep that rule, and only this module decides when a frame passes
from one to the other. Entering the back before the selection ends keeps one frame at a
time as fast as before (the sink is fetched during the selection, as in the trace's
order). The back stage waits for the previous frame's last output beat because the
softmax and the accumulator hold one frame's state; the next frame's page fetches
therefore start after it (a next step: start them at the previous frame's end segment,
which needs the frame on every token). The property file proves that two frames never
share a bank, and that a frame's thresholds are not offered to the scan before its
selection is done, under the environment's protocol (assumed: `spa_front` holds a frame
from its start until `f_free`, a frame starts only with `load_ok`).

**Timing.** `k_start` one cycle after the load; `f_free` in the cycle both conditions hold;
`idle` one cycle after `k_done`.

## spa_scores

**What it does.** The score store of two frames. A ranked front frame's `n_cand` scores
(from `spa_cent`, one a cycle) go into its half (`w_par`) of two score RAMs
(*asp_ram_sdp*, `N_CAND_MAX` words each); then `spa_bounds` finds the tier thresholds over
that half and `done` pulses (the front frame's selection is done). The other half is read by
`spa_rank`'s scan of the back frame (`r_addr`, `r_par`, while `r_sel`); while the back frame
is still the front frame (one frame at a time, or a short back stage), `r_sel` is low and
`spa_bounds` keeps the half until `done`. Golden: *tier_bounds* (per tier: none, all, or
*kth_select*).

**Why this shape.** Split from `spa_rank` (the two-frame revision): storing and selecting are the
front stage's job, scanning the back stage's, and with two frames in flight they run at
the same time on different frames. Two RAMs with their own read ports instead of one RAM
of twice the depth: the selection streams its half while the scan reads the other.

**Timing.** `n_cand` cycles to store (one score a cycle as `spa_cent` delivers), one cycle,
then `spa_bounds` (three cycles and one `spa_select` per two distinct boundaries) to
`done`; a read returns its word one cycle after its address.

## spa_cfetch

**What it does.** The front frame's centroid fetches. For a ranked frame, the candidates'
int8 centroids (`D` bytes each, ascending page order) as fetch commands, cut where the page
index is a multiple of `CENT_CHUNK` and at the last candidate (`CENT_CHUNK = 0`: one command,
the trace's own fetch); `busy` until the last command is taken. Golden: *cent_fetches*.

**Why this shape.** One command for the whole centroid range would hold the port for `4
n_cand` beats (about 4,000 at 16k tokens) while the back frame's key side starves; chunks
let `spa_sched` put the back frame's fetches between them. The cut at page multiples of a
power of two keeps a chunk of 4 candidates one 512-byte request, aligned, when the region
is. A ranked frame without candidates issues nothing (the property file proves no command
is empty).

**Timing.** The first command one cycle after `start`, then one a cycle while taken.

## spa_pfetch

**What it does.** The back frame's fetch commands in the trace's order after its
centroids: the sink page (only once `cent_wait` is low: the frame's centroids are all
issued, so its sink follows them as in the trace), per selected page its header (9 beats
with levels, 1 without), key planes (`16 npk` beats) and value planes (`16 npv` beats),
the tail's raw pages, and an end segment (no fetch). Each command carries its segment
(kind, beats, planes, valid tokens). Golden: *page_commands*.

**Why this shape.** The page half of the old `spa_sched` (the two-frame revision): with two frames
in flight the centroids of the next frame and the pages of this one are issued by
different sources, so each source is a module and `spa_sched` only chooses between them.
The tail counter `tok_q` counts issued tail tokens in 17 bits: `n_tail` is a u16, and after
the last page of `n_tail = 65,535` it holds 65,536 (a 16-bit counter wrapped to 0 there, so
`tok_q < n_tail` held again and the tail was fetched forever; a review).

**Timing.** One cycle per command while taken; a page's commands wait for `spa_rank`'s next
page.

## spa_sched

**What it does.** Issues the commands of its two sources on the one port: the back frame's
(`spa_pfetch`) and the front frame's centroid chunks (`spa_cfetch`). A centroid chunk goes
when no back-frame command waits, or when `CENT_EVERY` back-frame commands went since the
last one (`CENT_EVERY = 0`: chunks first); a command offered to the cutter while it is
busy keeps its source until it is taken. Every command is one command to *asp_burst_cut*
(at most 16 beats a request, never across 4 KiB, at most `MAX_OUT` in flight; the end
segment has none) and, in the same cycle, one segment descriptor in its output register.
Golden: *issue_pick* (the choice), the cut of *spa_frame.requests*.

**Why this shape.** Because the image is one operand on one pseudo-channel and the unit
uses one tag, responses return in request order, so a queue of segment descriptors is all
the response side needs to know what each beat is, with two frames in flight as with one:
a centroid segment is always the front frame's (`spa_cent` takes it) and every other kind
the back frame's, so no frame tag is needed on the segments (the written design of
2026-11-23 had one; the kind already is it). The request order is no longer the
concatenation of the frames' traces: the next frame's centroid requests go between this
frame's (contract section 6, amendment 2026-11-24); each frame's own requests keep its
trace's order, which the unit bench checks (*merges*). The lock keeps the command the
cutter sees stable (property file).

**Timing.** One cycle per command, then one request per cycle while fewer than `MAX_OUT`
are outstanding.

## spa_route

**What it does.** Pops the segment queue (*asp_fifo*, `SEG_DEPTH`) and sends every response
beat to its side: centroid beats to `spa_cent`; a raw page's first beat (value scales) to
the value side, its 64 key beats to the key side and its 64 value beats to the value
side; a header's first beat to the value side and its level beats to the key side; key
and value planes to their sides; an end segment becomes an end marker for the value side.
Each beat carries its part, its index in the part, the planes read and the valid tokens.
`cpl` pulses on each request's last beat.

**Why this shape.** Sides never wait for each other here. Until 2026-11-23 a header beat
waited until the side it overwrites was idle; the barrier never bound and was removed, for
these reasons. The value side's header state (the scales) is read only when a token is
loaded (`spa_planes` latches the token's scale), so overwriting it afterwards is harmless.
The key side's (the levels `lo`, `hi`) is read by `spa_dot` while a token sits in its token
register; but page `p + 1`'s level beats follow page `p`'s value beats on the one ordered
stream, and page `p`'s value planes cannot be taken past their second token before
`spa_smax` has page `p`'s maximum (its first value token waits for it), which needs page
`p`'s last key logit out of `spa_dot`. So when a level beat of page `p + 1` arrives, no key
token of page `p` is left anywhere on the key side, at any lane count (a review;
the two mutation survivors on that line were this dead logic).

**Since the value buffer (the second revision, 2026-11-23).** With `VBUF > 0` the value planes of page
`p` no longer hold the stream: they are taken into the buffer at the port's pace while the
value side is still waiting for page `p`'s maximum, and page `p + 1`'s level beats can
reach the key side while `spa_dot` still works on page `p`'s last key token, whose levels
it reads from its token register for `D / LANES` cycles. The argument above then fails, so
the key side has a barrier again, in `spa_planes` (`meta_hold` from `spa_dot`'s `busy`): a
level beat waits while `spa_dot` holds a token. It is the old header barrier for one side
only, and it costs at most the cycles of one token per page.

**Timing.** One beat per cycle through a spill register (1 cycle).

## spa_psplit

**What it does.** Sits between `spa_route` (the value side: the value buffer) and each
`spa_planes`, and makes every plane beat carry one token. At `D = 64` a token's 2-bit
plane is 16 bytes, so a plane beat `b` holds tokens `2 b` (bytes 0..15) and `2 b + 1`
(bytes 16..31); the module sends it on as two beats, first the low half, then the high
half, each in the low 16 bytes of a beat with the rest zero, numbered `2 b` and `2 b + 1`
within their part. Header, raw and end beats go through unchanged, one a cycle. At
`D = 128` it is wires.

**Why this shape.** `spa_planes` relies on one rule, one token per plane beat (beat `t` of
plane `j` is index `16 j + t`, and the last plane's beat completes token `t`). Keeping
that rule and cutting the beats in front of it leaves `spa_planes`, the plane buffers and
everything after them unchanged at both widths; the alternative, two tokens out of one
beat inside `spa_planes`, would change its hold rule and its RAM addressing. The cost is
one output register (256 bits of data and the part fields) per side. The index arithmetic
is a concatenation, `{idx, h}`: plane `j`'s beat `b` becomes `2 (8 j + b) + h = 16 j +
2 b + h`. Its input ready is `!full || (o_ready && last)`: from the output register's state
and the next stage's ready, which in `spa_planes` is a flip-flop (its input spill register).

**Timing.** One cycle from the input to the output register; a plane beat takes two cycles
(one per token), any other beat one. At `D = 64` the consumers take a token every
`D / LANES = 2` cycles at most and `spa_planes` a token every two cycles, so the halving
is not on the critical rate except where the port would give more than one beat a cycle.

## spa_planes

**What it does.** For one side, assembles one token's `D` stored bytes at a time (128 at
the base point; at `D = 64`, each plane beat as `spa_psplit` cut it). A plane
beat `t` of plane `j` holds token `t`'s 2-bit lanes; planes `0 .. np-2` are buffered (one
16 x 256 *asp_ram_sdp* each) and the last plane's beat `t` completes token `t` with the
unread planes 0. Raw beats are gathered four to a token. Header beats are kept (the key
side keeps `2 D / 32`, 8 at `D = 128` and 4 at `D = 64`: `lo`, `hi`; the value side 1: the scales), and each token takes its value
scale from them. Tokens carry their index, valid flag (index below the part's valid tokens:
the tail's partial page), planes and raw flag.

**Why this shape.** At `D = 128` a token's plane is exactly one beat, so a token completes
on the last plane's beat with one buffered read per earlier plane; nothing waits for a
whole page. The timing package (2026-11-23) reshaped the read path after the first link,
whose failing paths ran from `spa_route`'s segment FIFO through the beat decode and the
token stage's handshake into the plane RAMs' read address (9 levels, then 774 loads):
the beats now enter through a *spill_register*, so decoding starts from flip-flops and
`in_ready` is a flip-flop; and `t_ready` reaches only the token stage's valid. A token
held by a slow consumer keeps the RAMs re-reading its address, so while one is held no
other token is loaded, no header beat is taken (the held token's page keeps its levels)
and no plane beat is written at the held token's address; every other beat flows on. The
read address is therefore a choice between the registered beat's token and the held one,
decided by flip-flops alone. `meta_hold` (a level input) also keeps header beats out:
the key instance gets `spa_dot`'s `busy`, so a page's levels are not overwritten while the
token `spa_dot` holds still reads them (`spa_route`, "since the value buffer"); the value
instance ties it low (a value token latches its scale when it is loaded).

**Timing.** Two cycles from the completing beat at the input to the token (the input
register, the read); one beat per cycle; a token every two cycles at most (the consumers
take one every `D / LANES` or `D / VLANES` cycles, 4 at the base point).

## spa_dot

**What it does.** Per key token, the base-2 logit of every query: the token's bytes go
`LANES = 32` at a time from the token register through three registers, stage 1 (the
selected chunk of the token and of the page's levels), stage A (its level products from
`spa_rl` lanes) and stage B (the keys from `spa_deq` lanes), then `G_MAX` MAC lane groups
and adder trees form `s_g = q_g . k'`, then `y_g = floor(s_g kappa_q / 2^(kf - 8))` (a
left shift when `kf < 8`, at most `8 - KF_MIN`) in two registered stages, and the logits
wait in a buffer of `TAGS = 16` entries and an output register (a spill register) for the
softmax.

**Why this shape.** The dequantizer sits right before the multipliers so that lanes, not
whole tokens, carry the level arithmetic: 32 lane dequantizers, not 128. Each stage holds
one job: the chunk select (stage 1), the level product `r L` (stage A), the dequantization
(stage B); in the link opspa6 and an earlier link the chunk select and `spa_rl` in one cycle
were the deepest paths of the design (11 to 13 levels), and stage 1 has been there since
the timing revision of 2026-11-25. The multiply by *kappa_q* and the shift are separate stages (a DSP
product, then a barrel shift), and *kappa_q* and the shift amount are registered first
(static while a frame's tokens are in flight: the back frame's register changes only at
`k_start`, when the unit is empty, `hw/fv/op_spa_props.sv`; in opspa6 the back frame's
`kf` reached the shift through 10 levels).

**Nothing past the token register stalls** (the timing revision of 2026-11-25). Stages 1, A, B, the MAC lanes, the
adder trees and the logit stages are registers loaded in every cycle, with no enable; a
token is taken only while its tag fits in the tag FIFO (`TAGS` tokens past the token
register at most, each tag given back when its logit leaves), and every logit has a place
in the `TAGS`-deep buffer (`asp_fifo`), so no stage ever has to wait for the softmax. The
output register after the buffer lets the softmax start from flip-flops (its entry maximum,
fed from the buffer's distributed RAM, was the fit's worst path, record `9efe52`); a token
there holds no tag, so `TAGS + 2` are in flight at most. Until
then two spill registers carried the chunk, and the softmax's ready reached the MAC lanes'
accumulators: in an earlier link their fill enables drove 2,055 and 1,282 loads over six
clock regions, and 4,344 failing endpoints ended in the MAC lanes' DSPs. The latency of a
token is 18 cycles from its handshake to `y_valid` (16 at `D = 64`); at `D / LANES = 4` five tokens are in flight, at 2
about nine, so 16 tags cost nothing in throughput at either width (the two FIFOs are
distributed RAM of 32 words, the same at 8 or 16 entries).

The queries' chunk comes from *spa_qbuf*'s read port: `q_addr` is stage A's chunk index (a
flip-flop), so `q_data` holds that chunk in the cycle its keys are in stage B. `c_q` is 0
whenever the token register is empty, so an idle unit asks for chunk 0 two cycles later
(property *a_idle_chunk0* in `hw/fv/spa_dot_props.sv`; *a_credit* there checks that at most
`TAGS` tokens are taken and not yet answered).

The MAC lanes are the library's *asp_mac_lanes* with `DSP = 1` and `PIPE = 2` (the timing revision of 2026-11-25;
`PIPE = 1` since the second revision, 2026-11-23): the operands go into each DSP's A and B registers and
the product into its M register before the add, so no path runs from stage B or the query
RAMs through a multiplier.

`busy` is the token register's valid (`tv_q`): while it is high the levels `lohi` are
read, so `spa_planes` takes no level beat (the barrier of the value buffer).

`LANES` is 32 or 64 (the values simulated bit-exact, contract section 4, 2026-11-24): any
other value stops the elaboration here (below 32 `spa_qbuf` refuses it too: a RAM word holds
one beat of a query).

**Timing.** `D / LANES = 4` cycles per token; from its last chunk 3 (stages 1, A, B) + 3
(MAC) + *STAGES* + 2 (logit) + 1 (buffer) + 1 (output register) cycles to `y_valid` (four cycles more
than before the timing revision of 2026-11-25: stage 1, the MAC's operand registers, the buffer and the output
register).

## spa_smax

**What it does.** The online base-2 softmax between the key side and the value side,
as three functional units and nothing else (split 2026-11-23; behaviour unchanged, an
equivalence proof against the version in bitstream *opspa3*, below):

| Unit | Its one job | Golden |
|---|---|---|
| `spa_smax_ybuf` | the key side: keep each entry's logits, track the entry's maximum, queue its reference candidate `mb = ceil(max / 256)` | `entry_ref` |
| `spa_smax_ref` | at an entry's first value token: the frame's reference `m` and whether the sums must be rescaled, by how much | `ref_update` |
| `spa_smax_wpipe` | per value token: its weight `e` from the table, in three stages | `token_weights` |

`smax_weights` is the three golden functions called in turn, so the unit benches and the
module bench check the same arithmetic.

```
  y stream ──► spa_smax_ybuf ──────── ref (mb) stream ────────┐
  (logits)     buffer halves,                                 │ take = first_take
               entry max, u_refs                              ▼
                  ▲   │                               spa_smax_ref ── m, up, resc ──┐
          free    │   │ rd_par, rd_data (registered)                                │
          (done)  │   ▼                                                             ▼
  v stream ─────────► spa_smax_wpipe : LOGIT ─► TABLE ─► WEIGHT ─────────────────► w stream
  (value tokens)      first_take, done, rd_addr          (spa_exp_rom)             (tokens + e)
```

**Why this shape.** Within a page the keys arrive before the values, so the page maximum is
known before any value is weighted: one pass, no logit buffer beyond two pages. The only
thing that orders the two sides is one wait: an entry's first value token is taken only
when the entry's `mb` is at the head of the candidate queue (`v_ready` needs `ref_valid`). That is why
`spa_route` needs no barrier. The pulses between the units are of the value side: when an
entry's first token is taken (`first_take`) the candidate is popped and the reference
decided; when its last token is taken (`done`) its buffer half is freed.

**A worked example** (one query, entries of four tokens instead of 16; the numbers are
`model/op_spa.py::entry_ref`, `ref_update`, `token_weights` and the table `exp_entry`;
`model/test_op_spa.py::test_smax_units_by_hand` checks them). Entry A, the frame's first:
logits `520, 300, -100, 512`; `spa_smax_ybuf` tracks the maximum 520 and queues `mb =
ceil(520 / 256) = 3`; `spa_smax_ref` sets `m = 3`, no rescale. `spa_smax_wpipe`: token `y =
520`: `u = 768 - 520 = 248`, index `248 >> 2 = 62`, shift `0`, `e = LUT[62] = 33,486`; `y =
300`: `u = 468`, index 53, shift 1, `e = 36,914 >> 1 = 18,457`; `y = -100`: `u = 868`, index
25, shift 3, `e = 49,991 >> 3 = 6,248`; `y = 512`: `u = 256`, index 0, shift 1, `e = 65,536 >>
1 = 32,768`. Entry B: logits `1300, 900, 1290, 640`, `mb = ceil(1300 / 256) = 6 > 3`: `m`
rises to 6 and B's first token carries `resc = 1`, `up = 3` (`spa_vacc` shifts `acc` and
`den` right by 3 before adding it); B's weights are `34,591, 11,711, 33,850, 5,792`.

**Timing.** Three cycles from a value token to its weights (LOGIT, TABLE, WEIGHT); one token
per cycle.

**Equivalence of the split.** An equivalence check of this file and its three units against the
single-module `spa_smax` of tag `linked-opspa3` (the RTL of bitstream *opspa3*, c45fba0),
same inputs every cycle, every output equal every cycle after reset (payload included,
also when not valid), entries of four tokens, 8-byte codes: proven by `abc pdr`
(unbounded) at `G_MAX = 1` and `G_MAX = 2`; the same equivalence check with `up` saturated at 62 in
`spa_smax_ref` fails (the study's design log, 2026-11-23).

## spa_smax_ybuf

**What it does.** The key side. Every logit word (`G_MAX` queries) is written to the
buffer (instance u_buf, *asp_ram_sdp*, 32 words) at `{key_par_q, y_tok}`: two halves of 16 tokens,
one per open entry. `kmax_q` is the entry's maximum so far per query: the first token
(`y_tok = 0`) starts it, a later *valid* token (`y_ok`) can raise it (the generate block gen_max). At the
entry's last token (`y_last`) the candidate `mb = ceil(ymax / 256)`, computed as `(ymax +
255) >>> 8`, is pushed into the candidate queue (instance u_refs, *asp_fifo*, two deep) and `key_par_q` flips to the
other half. The value side reads the half `rd_par` (`val_par_q`) names; its `free` pulse
flips `val_par_q`. `open_q` counts the entries begun and not yet freed.

**Why this shape.** Two halves are enough because the value side of entry p runs while
the key side of entry p + 1 fills: `y_ready` is low at a first token when `open_q = 2`,
and at a last token when the queue is full, so no half is overwritten before it is freed.
`start` puts both sides on half 0 with nothing open (the queue empties itself: every
entry's candidate is popped by its first value token).

The candidate is pushed the cycle after the entry's last logit, computed from `kmax_q`
(which then holds the entry's maximum) instead of from the logit word as it arrives
(revision n1, 2026-11-29): in the 1B kernel's routed design the path from `spa_dot`'s
output register through the 48-bit compare and the rounding add into the queue missed
300 MHz by 0.28 ns. `pend_q` marks the push owed; the last token's room check counts it
(`ref_count + pend_q < 2`), which never holds back a token: at most two entries are open,
so at an entry's last token at most one other candidate is queued or owed.

**Timing.** `mb` is at the queue's head two cycles after the entry's last logit; a buffer
read returns its word one cycle after its address; one logit per cycle.

## spa_smax_ref

**What it does.** Holds the frame's reference `m_q` (one 41-bit signed value per query)
and `m_set_q` ("the frame has a reference"). At `take` (an entry's first value token is
taken, its candidate `mb` at the queue's head): the frame's first entry sets `m = mb`; for
a later entry, per query, `rise` is `mb > m`; such a query raises `m` to `mb`, and its `up =
mb - m` is the shift the accumulator applies before the entry (saturated at 63: an int64
shifted right by 63 already holds only its sign); `resc` is "some query rose". `up` and
`resc` are combinational from `mb` and `m_q`, read by `spa_smax_wpipe` in the same cycle;
`m` moves at the clock edge.

**Why this shape.** The decision is the one place where the frame's history (the
reference so far) meets the new entry; keeping it in its own block makes the online
softmax's one rule visible: the reference only rises (`hw/fv/spa_smax_ref_props.sv` proves
`m` never falls within a frame), and every rise is a rescale of at least one bit.

**Timing.** `up`, `resc` in the `take` cycle (0 cycles); `m` one cycle after it.

## spa_smax_wpipe

**What it does.** The weights, in three stages that each hold one token and advance when
the next stage is free (`weight_en`, `table_en`, `logit_en`, from `w_ready` back):

```
   v stream          LOGIT                  TABLE                    WEIGHT          w stream
 keep? ──► logit_pass_q, _up_q ──► table_pass_q, _up_q ──► weight_pass_q, _up_q ──► w_code ...
 (first:   logit_resc_q,            table_resc_q             weight_resc_q          w_up, w_resc
  up,resc) logit_addr_q             table_idx_q ─► u_lut ─┐
     rd_addr ─► buffer ─► rd_data ─► u ─► idx, sh, zero    table_sh_q, _zero_q ─┴► e ─► weight_e_q ─► w_e
```

*Entrance:* a token is taken when LOGIT is free; an entry's first token (`v_first`:
`v_tok = 0`, not the end marker) also needs its reference (`ref_ok`). Invalid tokens are
dropped here (`v_keep`); the end marker passes. A first token loads `logit_up_q` and
`logit_resc_q` from `spa_smax_ref`; the next token kept clears `logit_resc_q`, so `resc`
rides only on the entry's first token while every token of the entry carries its `up`.
*LOGIT:* the buffer's word arrives (`rd_data`), and `u = 256 m - y` gives the table index
`idx = (u >> 2) & 63`, the shift `sh = u >> 8` and `zero = (u >> 8 > 17)`. *TABLE:* the
table `spa_exp_rom` is read. *WEIGHT:* `e = zero ? 0 : LUT >> sh`.

**Why this shape.** Both memories read one cycle late (registered reads), so each is given
the address of the token *entering* its stage, or, when the stage holds its token, that
token's address again (`rd_addr = load ? v_addr : logit_addr_q`; the table likewise):
`rd_data` is always the logit of the token in LOGIT and `lut` the table word of the token
in TABLE. The pipeline registers are written as "this stage takes the previous stage's
token when enabled" (`else if (table_en)`), the shape *hardware-style.md* S3 allows; only
`logit_resc_q`, with two causes, has a next-state signal.

**Timing.** 3 cycles from a value token to `w_valid`; one token per cycle.

## spa_exp_rom

**What it does.** The 64-entry table of 17-bit weights `round(2^16 2^(-i/64))`, one word a
cycle, registered; the contents come from `hw/rtl/gen/exp_rom.svh` (`model/gen_exp_rom.py`).

**Why this shape.** It replaces the library's *asp_rom*, whose variable *INIT* select
`asp prove` cannot read (yosys x-fills it): one constant compare per entry instead.

**Timing.** 1 cycle.

## spa_vmul

**What it does.** The value-side products of one accumulator operation, three registered
stages with no stall: `VLANES` `spa_deq` lanes for `v'`, then `sv v'`, then `e_g sv v'` for
every query.

**Why this shape.** `sv v'` is shared by the queries, so the product per query is 17 x 25
bits (one DSP each) rather than 33 x 8. Only the stage valids are reset; the payload
registers are read under their valid only, and resetting them made Verilator refuse the
build at `VLANES = 64` (a zero of 11,008 bits, WIDTHCONCAT; a review).

**Timing.** 3 cycles, one operation per cycle.

## spa_vacc

**What it does.** The weighted value sums of one frame, as three units in a row (split
2026-11-23; behaviour unchanged, see the equivalence below):

```
 w stream ──► spa_vseq ── op (one chunk operation) ──► spa_vmul ── o (+ products) ──► spa_vrf
 (tokens,     sequencer: tokens to CLEAR / SHIFT /     3 stages: e sv v'             acc rows, den
  end marker) ADD operations, READ, CLEAR passes                                        │
                  │ r_valid, r_qlast, r_last; rd_take, rd_query ───────────────────────────►│ r_row, r_den
                  └───────────────────────────────── r stream (to spa_out) ◄────────────┘
```

`spa_vseq` decides *what* happens to the accumulator each cycle; `spa_vmul` forms the
products; `spa_vrf` holds `acc` and `den` and applies each operation to them. A value token
is four ADD operations (after SHIFT passes of four operations, one bit each, as many as
its largest `up`, when it asks for a rescale); the end
marker waits for `spa_vmul` to drain and then reads out `g` queries; a CLEAR pass follows.

**Why this shape.** The sequencer's state (which pass, which chunk, which query, the held
token) and the accumulator's state (32k bits of rows and `den`) were one file before; the
only thing they share is the operation, which goes through `spa_vmul` between them, and the
read-out handshake.

`VLANES` is 16, 32 or 64 (the values simulated bit-exact, contract section 4,
2026-11-24): any other value stops the elaboration here.

**Timing.** 4 cycles per value token (8 with a rescale), 3 more to the accumulator; the
read-out `4 g` rows as the packer takes them.

**Equivalence of the split.** An equivalence check of the three units against the single-module
`spa_vacc` of tag `linked-opspa3` (c45fba0), every output equal every cycle after reset, at
a reduced point (`D = 64`, `G_MAX = 1`, `VLANES = 32`, `ACC_W = 16`): proven by `abc pdr`
with a stand-in for `spa_vmul` (three registered stages whose products are a packing of
its inputs; `spa_vmul` itself is unchanged and instantiated the same way in both); with the
real `spa_vmul` `abc pdr` did not finish, as before the split (the study's design log, 2026-11-23). A mutant (`den` shifted logically instead of arithmetically) fails the same equivalence check.

## spa_vseq

**What it does.** The sequencer. State `IDLE` takes a value token or the end marker; a
token goes to `SHIFT` (when `w_resc`) or `ADD`, each a pass of four chunk operations
(`c_q` counts the chunks, `op_code` is chunk `c_q` of the held token's code). A SHIFT pass
moves every query whose shift is not done by one bit (`op_up` is 1 there, 0 elsewhere) and
takes one off each such shift in the held token; the passes repeat until every shift is
done, then `ADD` follows (timing package, 2026-11-23, below *spa_vrf*); the end
marker goes to `READ` (or, with `g = 0`, straight to a CLEAR pass), where one row of query
`qs_q` leaves per cycle the packer takes it (`rd_take`); after the last row a CLEAR pass of
four operations runs (`clr_q` counts its rows down; a CLEAR pass wins over every state).
`op_first` marks the operation on row 0 of its pass, when den follows: `clr_first` for a
CLEAR pass, `chunk0` for the others. `drain_wait` holds an end marker back while `fl_q` (the
operations of the last three cycles, `spa_vmul`'s stages) is not empty.

**Why this shape.** The read-out must see every sum, so the end marker waits for the
products in flight; `hw/fv/spa_vseq_props.sv` proves that no row is read while an operation is
issued or in flight.

**Timing.** 4 cycles per value token (8 with a rescale); the read-out `4 g` rows at the
packer's pace, no row offered in the cycle after one is taken (*spa_vrf* rotates then; the
packer takes a row every 9 cycles at the base point, so no cycle is lost); the CLEAR pass
4 cycles.

## spa_vrf

**What it does.** Holds `acc_q` (G_MAX x 128 int64) as a register file of four rows per query
that rotates by one row per operation or row read (`rot`), so every operation acts on row 0
of each query: CLEAR (`0`), SHIFT (`acc >>= 1`, arithmetic, for each query whose `up` is
not 0: *spa_vseq* repeats the pass `up` times) and ADD (`acc +=` the
products `o_p`, sign-extended). `den_q` follows on the first row of a pass (`o_first`): zero,
shifted, or plus the token's weight. The read-out offers row 0 and `den_q` of query `rd_query`.

**Why this shape.** Rotation means no wide multiplexer on the 32k accumulator bits and no
read-modify-write hazard (a RAM of four rows would have one). The shift has its own pass so
that the shifter and the adder are on different operations, not in series. Until the
timing package the shift was a 64-bit barrel shift by `up` (0 to 63) in each of the 128
lanes, the largest block of the unit's LUTs (most of this module's 36k); it is now a shift
by one bit, and a rescale of `up` bits takes `up` passes. On the captured Llama frames
(probe in the timing package's decisions entry) 98 % of the queries' shifts at an entry
are 0, and the largest seen is 16, so the extra passes cost a handful of cycles per frame;
a hostile frame with `up = 63` costs 62 extra passes (248 cycles) per rescale. The rotation's
enable reaches every accumulator bit; in the first link it came from a LUT and drove 24,892
loads through 6.3 ns of routing, so it is now a flip-flop (`rot_q`, which the placer can
replicate): an operation is announced a cycle early by *spa_vmul* (`o_soon`, its stages
never stall), and a row read rotates the rows one cycle after it (*spa_vseq* offers no row
in that cycle, and no operation follows a read that soon).

**Timing.** An operation reaches its row at the next clock edge; a row read rotates the
rows at the end of the next cycle; the read-out is combinational from the registers.

## spa_out

**What it does.** Each accumulator row leaves as 8 output beats (four int64 words each,
channel order); after a query's fourth row one beat holds `den` and three zero words
(*out_words*). `out_last` marks the frame's last beat and `done` pulses with it.

**Why this shape.** One register holds a row while its 8 beats leave, so the accumulator
rotates once per row, at the packer's pace. The beat on the port and `out_last` come
straight from registers (timing package, 2026-11-23, same cycles): with the shell's port
timing (`asp synth --shell-io`, the output needed 2.2 ns before the edge) the beat select
behind the port had 1.1 ns left.

**Timing.** One cycle from a row to its first beat; one beat per cycle; `33 g` beats a frame.

## op_spa

**What it does.** Wires the blocks above into the slot's ports: the input stream to
`spa_front`, the request and response ports to `spa_sched` and `spa_route`, the output
stream from `spa_out`; `cfg_opnd_base[1]` is the image, every descriptor base relative to
it; one request tag. Since the two-frame revision it carries the frame's fields from the front
register (`f_*`) to the back one (`k_*`, through `spa_frames`): the front stage's blocks
(`spa_qbuf`'s writes and `q_sum`, `spa_cent`, `spa_scores`, `spa_cfetch`) read `f_*`, the
back stage's (`spa_rank`, `spa_pfetch`, `spa_dot`, `spa_smax`, `spa_vacc`, `spa_qbuf`'s
reads) read `k_*`.

**Why this shape.** The blocks talk only through valid/ready streams and the frame's static
fields; the key and value sides run concurrently, joined only in `spa_smax`. The value
side's beats pass `u_vbuf` (*asp_fifo*, `VBUF` = 32 beats of beat, part, index, planes and
valid tokens; `VBUF = 0` wires them straight through) between `spa_route` and the value
`spa_planes`: without it the response stream, one beat at a time in request order, waited
for the value side (four cycles per value token below 8 bits) before the next page's header
and key planes could pass, so the key side idled while the values of the page before were
weighted. 32 beats is where the cycles stopped falling on the 4k captures of layer 0 (a
sweep without records, the study's design log, the second revision).

**Timing.** Per frame the sum in the paragraph at the top; the records give it per frame.

### Widths at the worst case the descriptor allows (2026-11-23)

Every count and datum of the engine against the largest value the formats allow
(descriptor fields at their type's limit; keys, values, centroids and queries symmetric
int8, `|k'| <= 128` after any reconstruction; `sv < 2^16`; `e <= 2^16`). "Refused" means
`spa_check` turns the frame into an empty one (contract section 5, amendment 2026-11-23).
The arithmetic is mine (derived, not a record); the frames that exercise the corners are
in `tb/op_spa/test_op_spa.py` (c1, c11, c12, c13).

| Field or quantity | Maximum | Register | At the maximum |
|---|---|---|---|
| `g` (u8) | 255 | `job_g` 3 bits | `g > G_MAX` refused; `g = 0` no job, no beats (was a hang) |
| `n_tiers` (u8) | 255 | compared | outside 1..4 refused |
| tier `kb`, `vb` (u8) | 255 | planes count 3 bits | anything but 2, 4, 6, 8 refused (bits 0 gave a zero-beat fetch, never ended) |
| tier `n` (u16, four) | 4 x 65,535 = 262,140 | cumulative counts 18 bits (`spa_bounds`) | fits |
| `n_cand`, ranked (u16) | 65,535 | score RAM 12 address bits, tie counts 13 bits | above `N_CAND_MAX` = 4,096 refused (the RAM would wrap); 4,096 runs (c7) |
| `n_cand`, unranked or dense | 65,535 | `spa_rank` index 16 bits (compared before it counts) | fits |
| `page_first + n_cand` | 131,070 | page 17 bits (`spa_rank`, `spa_sched`, `spa_check`) | fits; page x 2,048 < 2^28 in a 64-bit address |
| centroid fetch (beats) | 65,535 x 4 = 262,140 | `LEN_W` 18 bits (`spa_sched`, `spa_route`) | fits |
| `n_tail` (u16) | 65,535 | tail tokens issued 17 bits (`spa_sched`) | 4,096 pages, the counter reaches 65,536 (was 16 bits: wrapped to 0, refetched forever; c11 now passes) |
| tail page offset | 4,095 x 4,128 | 64-bit address | fits |
| *kappa_q* (u16) | 65,535 | `s kappa_q` 42 bits | `|s| kappa_q < 2^21 x 2^16`: fits |
| `kf` (i8) | -128 .. 127 | shift clamped at 63 right, 10 left | below `KF_MIN` = -2 refused; the clamp at 63 is exact (a 42-bit product shifted by 42 or more is already 0 or -1) |
| region bases (u32) | 2^32 - 32 | 64-bit address; region ends 34 bits (`spa_check`) | a base off 32 bytes refused; reads past the image refused |
| input beats of a frame | any | 16 bits, saturating | fewer than `2 + 4 g` refused; beats past the queries ignored |
| `cfg_frames` | 2^32 - 1 | 32 bits | fits |
| centroid score | 4 x 127 x 127 x 128 = 8,258,048 | `SCORE_W` 24 bits signed (2^23 = 8,388,608) | fits (c1); a query or centroid of -128 is outside the format and could reach 2^23 (not checked: 512 bytes of compares per frame) |
| token score `s` | 127 x 128 x 128 = 2,080,768 | lane 20 bits, sum 25 bits | fits |
| logit `y` | 2,080,768 x 65,535 x 2^10 = 1.396e14 | `Y_W` 48 bits (2^47 = 1.407e14) | fits, 0.8 % headroom (c1 reaches 1.38e14) |
| reference `mb`, `m`; `u = 256 m - y` | below 2^40; below 2^49 | 41 bits; 50 bits | fits |
| rescale shift | any | 6 bits, saturated at 63 | a sign fill, as NumPy's `>>` for 64 and more (c3: 1 to 63) |
| `sv v'`; `e sv v'` | 65,535 x 128; x 65,536 | 25 bits; 43 bits | fits |
| tokens of one frame | 65,535 x 16 + 16 + 65,535 = 1,114,111 | streams, no counter | entries are counted only as open (2 bits, 0..2) |
| `acc` | 1,114,111 x 5.5e11 = 6.1e17 | 64 bits (2^63 = 9.2e18) | fits (a rescale only shrinks it) |
| `den` | 1,114,111 x 65,536 = 7.3e10 | 64 bits | fits |
| level product `r L` | 254 x 255 | 16 bits | the divide is exact for every code (exhaustive test) |
| requests outstanding | `MAX_OUT` = 16 | *asp_burst_cut* | the port holds about 17 |


**The port's timing (timing package, 2026-11-23).** Every output of the unit leaves a
flip-flop through at most one LUT: `in_ready` is its own register in `spa_front`, the
output beat and `out_last` registers in `spa_out`, and the request passes a
*spill_register* (`u_req`) between `spa_sched`'s burst cutter and the port (the cutter's
beat count was 6 levels deep and failed the shell's 2.2 ns output timing in `asp synth
--shell-io`; the cutter counts a request as outstanding once it is in the register, so at
most `MAX_OUT` reach the port). The request register costs one cycle per request.