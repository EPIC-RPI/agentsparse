# Operator harness and runtime

A stand-in landing spot for a **dataflow accelerator unit called inside a model's forward
pass** (`docs/contracts/harness.md`, *Operator harness*; design note
[`docs/design/operator-slot.md`](../../../docs/design/operator-slot.md)). Per call, the shell
streams input frames into the unit, the unit fetches resident HBM operands (weights, bias, KV
cache, metadata) over the `memory-path` request/response port, and the shell drains output
frames back to HBM.

`agentsparse.runtime` exposes one operator signature across four bit-exact backends:

- **`golden`:** the unit's Python/NumPy golden function in process.
- **`sim`:** the full `op_krnl` RTL under cocotb + Verilator on the calibrated HBM model.
- **`fastsim`:** the same `op_krnl` RTL + C++ port of the HBM model and protocol monitors,
  running **170–290× faster** than `sim` (~0.35–0.57 M cycles/s per process, up to 5.3 M
  cycles/s across 16 processes).
- **`card`:** persistent in-process XRT session on the Alveo U280 (bitstream 3 meets
  **300 MHz**; TinyLlama `op_topk_matvec` verified bit-exact across **all 2.19 billion output
  words** per run — see [`CALIBRATION.md`](CALIBRATION.md) and
  [`docs/host-overhead.md`](../../../docs/host-overhead.md)).

## Quick start

```python
from agentsparse import runtime

sess = runtime.open("card", "op_dense_small", params={"N_IN": 1024},
                    xclbin="build/opk3/op_krnl.xclbin")     # once per process (~0.2 s)
w = sess.load("layer0.w", w_int)          # resident HBM tensor (converted to unit layout)
b = sess.to(b_int, name="layer0.b")       # general host -> CardTensor (.cpu() reads back)
y = sess.call(x_int, w, b)                # host stream in -> host ndarray out
t = sess.call(x_int, w, out="card")       # keep output on HBM to chain into next call
sess.last_timing                          # {"host_s", "transfer_s", "kernel_s"}
sess.counters()                           # 21 hardware counters incl. res_active_cycles
sess.close()
```

In a hardware study (single-unit or multi-unit `[study] units`):

```bash
asp new my_op --flavor rtl --harness operator
asp -C my_op harness init [UNIT]                 # starter unit, golden model, OperatorUnitEnv tb
asp -C my_op regress --through sim_rtl           # unit testbench + protocol monitors
asp -C my_op harness sim                         # kernel-level sim (or --level unit for study tb)
asp -C my_op synth [--unit SECOND_UNIT]          # Vivado OOC cost per unit
asp -C my_op deploy build                        # ~1 min package + ~1.5–2 h link (94 min measured)
asp -C my_op deploy run                          # card run (acquires card lock in-process!)
```

## A study's unit in the slot, from `asp harness init` to fastsim

```bash
asp new my_attn --flavor rtl --harness operator
asp -C my_attn harness init attn --starter frame  # frame unit, captures, points, props
asp -C my_attn regress --through harness          # ... prove, then the kernel on fastsim
asp -C my_attn harness sim --backend fastsim      # the same points, on their own
asp -C my_attn bridge frames check captures/attn_tiny_attn   # golden vs a capture
```

- **The frame starter** (`starter.py`, templates in `starter_frame/`): a working unit with
  the interface a page-attention engine needs. A frame is a descriptor beat plus
  `G_MAX` (4) query vectors of `HEAD_D` (128) int8; the unit reads the pages the
  descriptor lists from a resident key image and returns per query the sum of its dot
  products with every key read; `DENSE` (cfg_user bit 0) reads every candidate page, the
  dense baseline (`[baseline] params = {DENSE = 1}`). Four modules on `asp_mac_lanes`,
  `asp_adder_tree`, `asp_burst_cut` and `spill_register`, each with golden function,
  testbench, property file (proven by `asp prove`) and walkthrough section. Replace its
  arithmetic, keep the harness pieces.
- **The `harness` step of `asp regress`** (`regress.py`; planned for an operator study with
  a `harness_points.json`, after `prove`): every point and its baseline through the whole
  kernel (the card's RTL) on `fastsim`, the C++ protocol rules on and the unit's property
  files bound in (also on `sim`), each call judged against the golden model; records at
  `sim_rtl` with `tools.backend = "fastsim"`.
- **Captured frames** (`docs/operator-frames.md`): a point `{"unit": U, "capture":
  "<stem>", "call": k, "with_baseline": true}` runs a capture's call; its outputs must equal
  the golden model's and the capture's expected rows.
- **Per-frame records**: for capture points and points with `"per_frame": true`, fastsim's
  frame timeline gives one record per frame (params `frame`, `frame_<identity>`; metrics
  `cycles` from the previous frame's output to this one's, `latency_cycles`, `requests`,
  `bytes_read`, `beats_per_request`, `bit_exact`), the baseline's per frame beside it.
  Requests and bytes are counted per time window: with frames overlapping, a window holds
  parts of two.
- **Registration**: a study's unit is named from any process as
  `"<study dir>::<unit>"` (`runtime.open`, `runtime.unit_info`, the injector's `unit`);
  `asp deploy build` records each study unit in the bitstream's `build.json`
  (`study_units`: study, descriptor, sha256 of the descriptor and every RTL source), so
  `runtime.open("card", "<unit>", xclbin=...)` finds it by name and refuses it when the
  descriptor or RTL changed since the link. The descriptor may declare `PORTS`, `CSR` (a
  cfg_user field map; `cfg_user` is packed from it when the function is absent) and
  `FRAME` (`units.check_descriptor`).

## Soft reset (`rtl/op_soft_reset.sv`, `asp deploy build --soft-reset`)

A kernel generated with `soft_reset=True` has `op_soft_reset` between the unit select and
the shell. Writing 1 to `SOFT_RESET` (0x018) aborts the running call: the unit's input and
responses are taken and dropped, its requests and output are cut once no transfer is
pending (a request still pending after 256 cycles, a hung unit holding the read adapter
full, is cut too and given to the adapter from a copy until taken), the unit is held in
reset, every output frame the call still owes (its frames less those the unit gave, none
when it gave them all or more) is written as one zero beat (the drain flushes), and once
the resident port and the feeder are quiet the call ends (STATUS: the call count advances, busy falls; busy stays high throughout, so no
START is taken early). Proven in simulation of the whole kernel with the monitors on
(`tests/test_operator_soft_reset.py`: a 24-frame call aborted after 150 cycles, then
calls bit-exact). Without it the generated top is byte for byte the one every recorded
bitstream was built from. `sess.soft_reset()` on the card (and automatically on a call
timeout) is coded; the engine study's bitstream has the register.

## Engine arrays (`engines.py`, opt-in)

**Experimental, frozen.** Engine arrays are kept as they are and not extended until better tooling (fit before a link, multi-kernel timing closure) makes them worth taking further (`docs/ROADMAP.md`, "Experimental and frozen"). They build and simulate; a study should not rest its evidence on them.

`kernel.write_build(..., engines={"op_spa": 4})` (or `asp deploy build --engines op_spa=4
[--engine-pcs 8,9,10,11]`) puts four copies of the unit behind its slot of the unit select,
each with an AXI master of its own (`m_axi_e0..e3`, one `sp=` line each, `HBM[8 + k]` by
default; `HBM[0:7]` stay the shell's). Frame f of a call goes to engine f mod N
(`rtl/op_eng_dispatch.sv`; engine k is started with its share of `cfg_frames`), output
frames come back in input order (`rtl/op_eng_collect.sv`), and engine k reads its operand
entries 1..3 from `rtl/op_eng_regs.sv` (0x400 + 0x40 k: base low, base high, bytes per
entry; its counters at words 10..15; `ENG_INFO` 0x200, `ENG_MAGIC` 0x204 "OPE1"), a bank
that watches `op_csr`'s AXI-Lite handshakes. The unit is unchanged. A unit that declares a
write port (`wr_valid`, `wr_ready`, `wr_addr`, `wr_beats`, `wr_dvalid`, `wr_dready`,
`wr_data`, `wr_dlast`, `wr_pending`) gets `rtl/op_wr_adapter.sv` on its engine's master:
KV append between frames. `engine_sim.run(unit, n, frames, images)` simulates a call
(fastsim or cocotb, the protocol rules on every master and every engine's ports, the unit's
property files bound in) and judges each frame against the golden function on its engine's
operands. N is a power of two (1..32; least-loaded dispatch 1..16). With more than 16
engines the banks fill 0x400..0xBFF and the kernel arguments that carry the `sp=` lines
move to 0xC00 and up. Without `engines` every generated file is byte for byte as before
(`tests/test_operator_engines.py`).

**The register bank before and after the 32-engine change**: `op_eng_regs` for 16
engines or fewer is proven equal to the version before it (kept as a test fixture,
`tests/data/op_eng_regs_before_32_engines.sv`; the bank decode
`0x100 <= word < 0x100 + 16 N` replaced `word[9:8] == 1 && word[7:4] < N`), every output in
every cycle after reset, by `asp equiv --against` (`verify/seqequiv.py`, abc pdr) on a
scratch rtl study holding the old file at its first commit
(`tests/test_operator_eng_regs_equiv.py`): N = 1, 2, 4 and 8 with both WR_PORT values,
N = 16 with a write port (707 s; WR_PORT reaches only ENG_INFO; the default 600 s budget
gave no verdict); a write decode one word off is a counterexample. N = 8 and 16 run in
the nightly tier. A kernel of up to 16 engines from the current source behaves as the
bitstreams built before the change (the proofs of `tests/test_operator_eng_regs_equiv.py`
above), though its source hash differs.

**Soft reset with engines** (`--soft-reset --engines ...`): the engines sit in
`op_soft_reset`'s unit reset and `rtl/op_eng_sr_gate.sv` sits between each engine and its
read adapter: a request the engine was showing when the reset began is kept on the bus
until taken (from a copy), no new one passes, every response beat is taken and dropped,
and the call ends only once every engine's port is quiet. Evidence: `asp prove` of the
gate on `fv/op_eng_sr_gate_props.sv` (`tests/test_operator_gate_proof.py`; each of four
mutations of the gate is a counterexample), its unit bench against
`model/soft_reset.py::eng_gate`, and an aborted call with bursts in flight on fastsim
(merge tier) and cocotb, the plain reader's property file (`fv/op_rd_probe_props.sv`)
stopping the simulation on any response beat it does not owe; a gate whose quiet ignores
outstanding bursts is caught there. With a write port each engine's also passes
`op_wr_sr_gate` (below) and the call ends once both of its gates are quiet. With soft reset the
per-engine beat counts are the beats the engines took (a reset's dropped beats are not
counted); requests and write acknowledgements saturate at all ones.
Live assertions are off in fastsim while `ap_rst_n` is low: before the shell's reset
synchronizer fills, the random initial state can show a unit a reset and a release that
are not the kernel's, and a property armed by them checks unreset state (the engine
study's `spa_sched_props` tripped so with four soft-reset engines at seeds 1 and 9). The
cocotb backend has no such switch yet: a property file there should arm on a reset held
for two or more cycles.

**The shell's property files in its unit benches** (since 2026-11-24): a module bench
under `tb/`, and the memory-path bench of the read adapter, binds the module's own file
from `fv/` as live assertions (`tb/__init__.py::harness_props`), so bench and proof
check the same file; the sequencer's files are formal only and stay unbound.
`fv/mp_rd_adapter_props.sv` holds the read adapter's properties in two halves, and
`asp prove --harness operator mp_rd_adapter` proves it at two points. The AXI master and
accounting half (AR rules, RREADY, credits, the limit, occupancy) is proven at the shipped
header (`mp_rd_adapter [default]`, about 50 s). The half toward the unit (a response only
for a request taken, order, exactly the requested beats with the last flagged) is NOT
proven at the shipped header: it is proven by k-induction at TAG_W=1, MAX_OUTSTANDING=4,
RSP_FIFO_DEPTH=4 only, the proof named `mp_rd_adapter [TAG_W=1,MAX_OUTSTANDING=4,
RSP_FIFO_DEPTH=4]` (a harness proof at a named, smaller point: decided 2026-11-26); at the
shipped header that half gave no verdict in 1500 s. The shipped-point verdict says it
compiled part of the file (`[default: N of M assertions ... compiled]`, and lists the rest).
Weaker than "proven" reads: at these proof depths a planted credit, limit or RREADY fault
gives `unknown`, not a counterexample, and only the unit bench (file bound) catches it:

| Fault | Shipped point, depth 4 | Narrow point, depth 6 | Bench, file bound |
|---|---|---|---|
| credit returned while the last beat is stalled | unknown | unknown | `a_credits` |
| limit + 1 | unknown | unknown | `a_limit` |
| RREADY always high | unknown | unknown | `a_rready_is_room` |
| limit - 1 | unknown | counterexample `a_ready_exact` | `a_ready_exact` |
| clean adapter | proven | proven | passes |

So an `unknown` from `asp prove` on a changed adapter is a reason to look, not a slow solver.
Why the narrow instance stands for the shipped one is an argument, in the file's header.
Gap, not fixed: the file is live only in the adapter's own unit bench. No kernel, engine
or fastsim simulation binds it (`kernel.sim_props` picks files by the unit's sources), so
its assumptions on the unit (a request never crosses a page) and on the memory (no read
beat without an open burst, which includes no reset with bursts in flight) are checked
against that bench's stimulus only.

**Which memory each master reaches** (`memory_plan.py`, `asp deploy build --bind PORT=MEM`,
repeatable): PORT is `in`, `res`, `out` or an engine `e<k>`, MEM `HBM[c]`, `HBM[a:b]`,
`DDR[0]` or `DDR[1]` (16 GiB each; channels 32 and 33 for the runtime, topology tags
`bank0`, `bank1`). An engine is bound to one bank, never a range, and never to a channel a
shell master's range covers. The binding is written into `link.cfg` and `build.json`
(`"memory"`, the engines' `pcs`); the runtime places operands on what each master reaches,
checks capacity per bank (host stand-in: 256 MiB per pseudo-channel, 16 GiB per DDR bank;
the card: the topology's sizes), and fastsim and cocotb give a DDR-bound master the DDR
read model `memory_plan.DDR_U280` (fitted on the card: one master per bank). Masters
bound to one DDR bank share it (`memory_plan.DDR_SHARE`, `memory_plan.share_model`,
`hwtools/sim.py::SharedBank`, the same in fastsim): each burst holds the bank `beat` cycles
a beat, plus min(`switch`, `turn_beat` x beats) cycles when the bank last served another
master, at least `floor` cycles, with constants per bank; two readers on DDR[0] read
0.907 / 0.308 / 0.135 beats per active cycle each with 16- / 4- / 1-beat bursts (card
0.910 / 0.309 / 0.135), two on DDR[1] 0.567 / 0.311 / 0.084 (the card's, measured beside
DDR[0]'s two; three constants on three points per bank: an interpolation of the card).
The banks are independent in the model: DDR[0]'s pair was unchanged by DDR[1]'s load on
the card, and whether DDR[1]'s pair is slower alone is not measured yet (CALIBRATION.md
section 4). `sim`/`fastsim`
sessions take `memory={"res": "DDR[0]"}`, `engine_sim.run(..., memory=)` the same.
A card tensor on a channel its master cannot reach is refused by the session, and fastsim
(cocotb) fails a read outside the memory a master is bound to. At most 15 masters per DDR
bank (the platform's limit). `--no-dense-small` leaves `op_dense_small` out of the kernel
(default unchanged).

**The plain reader `op_rd_probe`** (`model/rd_probe.py`): one input beat per frame names a
read pattern (COUNT bursts of BEATS beats at OFFSET + ((i * STRIDE) & MASK) in its image;
`rd_probe.sequential`, `rd_probe.scattered`), the output beat is the XOR of what was read.
As an engine array it calibrates memory: a call of N frames on rotation activates engines
0..N-1 (a COUNT 0 frame leaves an engine idle), and the per-engine counters give each
reader's beats per active cycle.

**Least-loaded dispatch** (`engines={"op_spa": {"n": 4, "dispatch": "least-loaded"}}`,
`asp deploy build --engines op_spa=4 --dispatch least-loaded`): for frames of unequal
cost, where rotation leaves engines idle behind a dear frame. Each frame goes to the
lowest idle engine, which is started for that frame alone (`cfg_frames` = 1;
`rtl/op_eng_lldispatch.sv`, an input FIFO of `ibuf` beats per engine); an order queue holds
every frame's engine and `rtl/op_eng_llcollect.sv` returns frames in input order from an
output FIFO of `obuf` beats per engine (at least one output frame: else an engine waits
for older frames to leave before its done, and the dispatch is a rotation again). Every
engine must hold the same resident operands (the session refuses `per_engine` and lists of
images; `engine_sim.run(..., dispatch="least-loaded")` refuses unequal images), and a unit
with a write port is refused (its appends are read by later frames on the same engine).
The price is the unit's own overlap of consecutive frames: on equal frames
(`op_dense_small`, 7 frames) rotation is faster (4 engines 523 cycles, least-loaded 686).
On the engine study's 32-frame sparse call (tier sets cycling with period 4, every engine
the same image; fastsim, the engine study's `op_spa` unit): 1 engine 59,128 cycles; 4 engines in
rotation 18,897 (beats per engine 5,386 / 6,950 / 5,250 / 8,800), least-loaded 15,998
(7,296 / 6,093 / 5,557 / 7,440), all frames bit-exact; cocotb equals fastsim cycle for
cycle on the stand-in (`tests/test_operator_engines.py`).

## Call sequencer (`seq_build.py`, `asp deploy build --sequencer`, opt-in)

**Experimental, frozen.** The sequencer is kept as it is and not extended; it has known defects, listed in `docs/ROADMAP.md` ("Experimental and frozen"), and is a roadmap item for better tooling. A study should not rest its evidence on it; drive calls from the host.

A program of calls runs on the card without the host between them. The sequencer
(`rtl/op_seq.sv` and its parts, golden `model/seq.py`) is a second AXI-Lite master on
the kernel's register bus (the vendored PULP `axi_lite_xbar`, `rtl/op_seq_xbar.sv`); its
registers are the window 0xE00..0xEFF (map in `model/seq.py`). A program is 32-byte
records in on-chip RAM: CALL (unit, frames, operand-table entries, expected RESULT
bytes, a watchdog), WRITE, LOOP (next token: `V[i] += stride[i]`, back to ENTRY while
`t < N_TOKENS`) and HALT, with an operand table of (base, bytes) entries. A CALL is
expanded into exactly the register words the runtime writes (`csr.call_registers`,
`engines.table_registers`), only those that changed since the last write (the runtime's
register shadow), then START, the STATUS polls, the FEED_IDLE and RESULT checks; it never
reads model data. The next CALL is compared with the shadow while the current call runs
(`op_seq_ahead`, `op_seq_compare`), so after a call only its changed words are written
(`op_seq_issue`): about 60 cycles from one call's end to the next START on fastsim. A
program started while the shell is busy halts at once (ERR_BUSY), a START the shell did
not take is ERR_START, and a watchdog halt ends its call by SOFT_RESET as ABORT does:
`--sequencer` needs `--soft-reset`. A WRITE record to a protected word (the shell's CTRL or
SOFT_RESET, the sequencer's own window; by the word the bus sees) halts with ERR_PROT at
that record before anything is written (a WRITE of CTRL once made a card run halt "done,
no error" with wrong outputs; the compiler refuses such records too). While a program runs, host writes to the shell are dropped
(`rtl/op_seq_hostgate.sv`; SOFT_RESET passes) and the sequencer halts with HOST_WRITE.
`rtl/op_cfg_hash.sv` hashes the configuration at every unit start (CRC-32 of
`model/seq.py::cfg_words`), so a host-driven and a sequencer-driven run of the same calls
can be compared by their hash lists. Without the option every generated file is byte for
byte as before (`tests/test_operator_seq.py`).

```python
with sess.program(sess2) as prog:          # recorded, not run; each call returns its
    sess.call(x, w); sess2.call(f, img)     # output tensor (runtime/program.py)
prog.compile(units=["op_passthrough", "op_dense_small", "op_spa"])
print(prog.listing())                       # one line per record
ref = prog.golden()                          # the program on the golden functions
seq = prog.run_fastsim("seq")                # one fastsim run, sequencer-driven
host = prog.run_fastsim("host")              # the same calls as the runtime makes them
prog.run_card(card_sess)                     # the card: trace, per-call hashes

with sess.program() as tok:                 # one token's calls, then N tokens of them:
    for k in range(K): sess.call(f0[k], img[k])
tok.loop(N, stream=frames_of_every_token, out=output_slots)  # {call: tensor}, token t
tok.compile(units=[...])                    # at base + t * stride (LOOP, V[i])
tok.run_card(card_sess)                     # loaded once; load=False STARTs it again
```

`asp seq dis STEM` lists an `operator-program` capture's records; `asp seq trace FILE`
lists a run's trace (a JSON file with `trace`: `run_card`'s entries or fastsim's words),
one line per call with its cycles and the gap to the previous call. `asp seq record RUN.json`
records a run (one record per program run: calls, gaps, cycles, hashes, halt code, what
ran; `bridge/program_run.py`, results.md "Program runs"); the dossier lists such records
in a table of their own. A fastsim program run returns each call's output region as it
stood when that call was over (`regions`; `final_regions` after the program), and the
golden program the same, so a later call that writes the same bytes hides nothing.

`fastsim`'s program mode (`fastsim/program.py`, `program.h`) runs a whole program in one
simulation and returns the unit's start and done cycles (the per-call gap), the hashes
and the output regions; `bridge/opprogram.py` stores a program as an `operator-program`
1.0 capture. `asp prove --harness operator` proves the bus master's and the host gate's
handshakes, and the step's, the waiter's, the compare's and the issue's protocol (`fv/`). Limits: 512 records, 1024 table entries, 512 trace entries
(`model/seq.py` PARAMS); data-dependent control (a stop on end of sequence) is not
possible by design; on the card, the runtime's register shadow is cleared after a
program, on success or failure (`Program.run_card`, which also compares the trace's
per-call hashes with the golden walk seeded from the shell's registers read back). The
trace keeps the last 512 calls; a longer program is checked whole through the chained
HASH_ACC, which counts every START since reset: the host reads HASH_ACC and HASH_COUNT
before START and compares them after the halt with the golden walk's hashes chained on
(`seq.hash_chain(hashes, start)`, `run_card`'s `chain`; fastsim starts from reset).

## Write port: a unit that writes its resident memory

A unit that declares the slot's write port (from the unit: `output wr_valid`, `input
wr_ready`, `output wr_addr [ADDR_W]`, `output wr_beats [BEATS_W]`, `output wr_dvalid`,
`input wr_dready`, `output wr_data [BEAT_W]`, optional `output wr_dstrb [BEAT_BYTES]`,
`output wr_dlast`, `input wr_pending [`OP_WR_PEND_W]`, `op_wr_params.svh`) gets
`rtl/op_wr_adapter.sv` on a write master: in the plain kernel on `m_axi_res`'s write
channels (the master that reads its resident operands; one writing unit per kernel), in an
engine array on its engine's master. A burst request is one INCR burst (1..MAX_BURST
beats, inside a 4 KiB page), its beats follow once its address was taken, byte i of a beat
is written only when `wr_dstrb[i]` is set (all ones without the port: whole beats), and
`wr_pending` counts bursts not yet acknowledged; a unit raises `done` only once it is 0
(the kernel does not rely on it: STATUS stays busy, and DRAIN_IDLE low, until every
burst is acknowledged, `wr_idle` in the generated top; an engine's `wr_acks` counts the
acknowledgements that come after its done).
Golden `model/wr_port.py` (`write_bursts`, `store`); property file
`fv/op_wr_adapter_props.sv`, proven by k-induction (`tests/test_operator_write_port.py`,
three mutations caught) and bound as live assertions in every kernel simulation with a
writer. A port declared wrongly (a net missing, a direction, a literal width) is refused
when the kernel is generated, naming each net and the port's declaration. The plain kernel
without a writing unit is byte for byte as before (`tests/test_operator_engines.py`).

**Soft reset with a write port** (`--soft-reset`, and so `--sequencer`): `rtl/op_wr_sr_gate.sv`
sits between the unit's write port and `op_wr_adapter` (in an engine array, one per
engine). While op_soft_reset holds the unit in reset it keeps the AXI write channel legal:
a request the unit was showing, untaken, stays on the adapter's input (from a copy) until
taken and no other request passes; every burst the adapter took gets all its beats: the
beat the unit was showing, untaken, is kept with its data, and every beat the unit no
longer gives is a filler with no byte enabled (data 0, strobe 0, so memory is not
touched), with `wlast` on the burst's last beat by count (a FIFO of the taken bursts'
lengths); a beat shown with no burst taken or requested for it never reached the channel
and is dropped; every B is taken (the adapter always takes them) and the call ends only
once the gate is quiet (`feed_idle && wr_quiet`: nothing owed, `wr_pending` 0). So a
request shown before the reset can still become one AXI burst after it, writing no byte
beyond the beat the unit had shown. Golden `model/soft_reset.py::wr_gate`; unit bench
against it (holds landing on a request owed, a beat owed, mid-burst, only B owed, a beat
with no burst; merge tier); `fv/op_wr_sr_gate_props.sv` proven, bound as live
assertions in every kernel simulation with a writer and soft reset; a fastsim abort of
`tests/data/op_wr_burst` mid-burst, the memory failing on any write the aborted call
leaves unsettled (an AW short of beats, a burst open, a B owed), the slot bit-exact after
it, and the same with the gate reduced to a wire failing (`tests/test_operator_wr_sr_gate.py`).
Outside a hold the gate shows the adapter a beat only once its burst was taken (the
adapter could not take it earlier), so a hold never withdraws a beat the adapter was shown;
the gate and the adapter are also simulated together with both property files live.
Not covered: a memory that never acknowledges a burst holds the soft reset for ever (as an
outstanding read does on the read side).

**Written memory as evidence.** The unit's descriptor gives `golden_resident(*operands,
**params)` (the resident operands after the call), its workload names ranges in
`readback` (`{label: (operand, offset, bytes)}`). `asp harness sim` and the regress
`harness` step read them back after the call (`Session.call(..., readback=...)`,
`sess.last_readback`; fastsim and cocotb from their memory model, the card from its
memory, the golden backend from `golden_resident`; with an engine array every engine's
image, labels `<label>@e<k>`), compare them with the golden image, and a run is bit-exact
only when they agree; the record's note names the ranges and metrics carry
`resident_bit_exact`, `resident_bytes_checked`.

**Written memory persists.** After a call of a writing unit (a write port, or a
descriptor's `golden_resident`) its resident tensors hold what it wrote on every backend,
as card memory does: `sim` and `fastsim` copy the simulated memory of every resident
operand back into the tensor, `golden` writes the `golden_resident` image, so the next
call (the writer's, or another session's reader on the same memory) reads the written
image (`tests/test_operator_writes_persist.py`: the strobe test unit followed by a read,
by `op_rd_probe` in another session, and on two engines). A writer's calls run one by one
in `call_many` (no fastsim batch), and a writer is not sampled (`sample_frames` refused).
On the card the read-back (one exact-range `xrtBOSync` per range) and a host partial write
beside the unit's bytes are covered by `tests/test_card_write_port.py` (card tier, NOT
RUN: no bitstream holds a writing unit; its docstring gives the link command); the same
scenario passes on fastsim.

**The unit bench**: `tb.common.WritePort(image, seed, p_req, p_data, ack)` on the unit's
`wr_*` (`OperatorUnitEnv(..., write=wp)`): requests and beats taken with gaps, bursts
acknowledged after a seeded delay, `wr_pending` as the adapter presents it, at most
`WR_MAX_PEND` pending; the burst, page, `wr_dlast` and stream rules checked; the beats
(with their strobes) written into the image the read memory serves; idle checked at each
`done`. `IDLE` holds the write port's idle inputs (driven only on a module that has them).

**HLS**: `asp harness init UNIT --starter frame --flavor hls --writes` writes the frame
unit's write variant (STORE: each output frame also into a resident log through the core's
m_axi write channels, the wrapper's `<unit>_wr_b` giving B from `wr_pending`;
`hls/__init__.py`).

**Engine arrays in simulation, recorded**: `asp harness sim --engines U=N [--engine-pcs
...] [--dispatch ...] [--bind ...]` runs the points of U (and their baseline) on N engines
of it (fastsim or cocotb), records with `params.engines` (and `engine_pcs`, `dispatch`),
metrics `engines`, the engines' traffic as `bytes_read`/`requests` and their beats per
active cycle.

## Partial writes

(Host-side writes; for a unit writing its resident memory see *Write port* above.)
`CardTensor.write(array, at=k)` writes rows `k..` of a `row` tensor's leading axis
(elements of a 1-D one, columns of a `column` one) and moves exactly those bytes
(`Buffer.sync_to_device(n, offset=...)`): a decode step appending to a resident KV cache.
On `sim`/`fastsim` the next call's memory image holds the write; on the card it is one
`xrtBOSync` of the sub-range, never rounded to pages (rounding would copy the host's
stale view of bytes the kernel wrote); coded, not run on a card.

## Study unit testbench environment (`operator.tb.common`)

`OperatorUnitEnv` is the standard cocotb environment for slot units:

- `OperandMemory([(base, image), ...], preset)` backs each operand with its own calibrated
  `AxiReadMemory` preset (`hbm_u280_banks2` by default, matching multi-channel placement;
  `asp harness sim --level unit` refuses `FixedMemory` for behaviour records).
- `await env.call(frames, cfg_user, bases, nbytes)` runs one call, `env.attach_monitors()`
  checks stream (`V1..V3`) and request/response (`R1..R4`) rules at the settled loop point,
  and `report_traffic(env, cycles, elems=n)` records `bytes_read`, `requests`,
  `beats_per_request`, `port_efficiency`, `res_active_cycles`, `active_port_efficiency`, and
  `preamble_cycles`.

## Slot interface, HBM placement & counters

| Signal group | Notes |
|---|---|
| `clk`, `rst_n`, `start`, `done` | Synchronous active-low reset; one `start`/`done` pulse per call |
| `cfg_user [32]`, `cfg_frames [32]` | Static per-call control word and frame count |
| `cfg_opnd_base [4*64]`, `cfg_opnd_bytes [4*32]` | Operand table: entry `0` = input stream; `1..3` = resident operands (output uses shell `OUT_BASE`/`OUT_BYTES`, dropping overflow beats safely) |
| `in_valid/ready`, `in_data [256]`, `in_last` | Framed 256-bit input stream (`in_last` at each frame end) |
| `req_*`, `rsp_*` | `memory-path` 256-bit read port (`TAG_W = 2`, `1..16` beats, no 4 KiB page crossing) |
| `out_valid/ready`, `out_data [256]`, `out_last` | Framed 256-bit output stream (1 output frame per input frame) |

- **HBM routing & cross-channel ordering:** Three AXI masters (`m_axi_in`, `m_axi_res`,
  `m_axi_out`) each address `HBM[0:7]` (2 GiB). Default placement stages inputs on `HBM[0]`,
  outputs on `HBM[2]`, chained `empty()` buffers on `HBM[1]/[3]`, and resident tensors
  round-robin across `HBM[4..7]` to avoid same-bank collisions. Because HBM switch return
  order on a single AXI tag is not guaranteed across different pseudo-channels, **use one
  `req_tag` per resident operand or fence one operand's reads before starting the next**.
- **Counters (`sess.counters()`, `"OPS2"` bitstreams):** `busy_cycles`, resident-port
  `res_requests`, `res_beats_requested`, `res_beats_delivered`, `res_req_stall_cycles`,
  `res_rsp_stall_cycles`, `res_occ_sum`, `res_occ_max`, **`res_active_cycles`** (cycles with
  resident read in flight or valid, `op_active.sv`), feeder `in_*` counters, and `out_*`
  counters.
- **Baselines:** `op_passthrough` reads no resident memory, so `asp harness sim` refuses it
  for resident-operand units — declare `[baseline] params` (e.g. `{DENSE = 1}`) or
  `[harness] baseline = "<dense_unit>"` in `study.toml`.

## Built-in units

- **`op_passthrough`:** Stream copy baseline and on-card buffer-chaining test.
- **`op_dense_small`:** Exact int8 matvec (`[frames, N_IN] x [32, N_IN] + optional bias`),
  exercising two resident channels and read fencing.
- **`op_topk_matvec` (`topk_matvec`):** Full-scale TinyLlama `down_proj` reference unit
  (`5632 -> 2048`, histogram top-`K`, 32-MAC beat-serial block-RAM accumulator, `DENSE`
  baseline mode in the same slot; [`units/topk_matvec/README.md`](units/topk_matvec/README.md)).

## Card lock & `fastsim` notes

- **Card procedure:** Require `brief.md` permission and `source /opt/xilinx/xrt/setup.sh`.
  A `card` session acquires the host's card lock (`<workspace>/.card.lock` or `lock_path`)
  in-process for its whole lifetime — **never** wrap `asp deploy run`, `runtime.open("card")`,
  or `tmi eval` in an outer `flock` on the same file unless `ASP_CARD_LOCK_HELD=1` is set
  (`docs/getting-started.md`).
- **`fastsim` options:** `checked=True` (default C++ `V1..V3` + `R1..R4` protocol checks;
  `"first"` or `False` optional), `max_cycles` (no 400k poll cap), and `sess.call_many([...],
  procs=N)` for parallel multi-process batches.
- **The simulated memory (both `sim` and `fastsim`, changed 2026-11-24):** bytes nobody
  wrote read `0xA5` (`memory_path/sim/env.py::POISON`), **not zero, by default**: the
  bytes a strobed write leaves in a beat no image or earlier write covered, and a
  read-back range outside every image. Earlier runs read zeros there; card memory is not
  zeroed, so a golden or a test that expected zeros relied on the simulator, not on the
  card. Cycle counts are unchanged by this. A host image (every operand the runtime
  passes, `empty()` tensors included) is written in full and never shows POISON. Also by
  default: every call (not only an aborted one) must end with its writes settled (each
  AW given its beats, each B taken), and a master that writes outside the memory it is
  bound to (`--bind`, or an engine outside its own channel, bind or not) fails as a read
  there does. Opt-in: `write={"aw_ready_p", "w_ready_p", "b_latency", "b_jitter",
  "seed"}` (`fastsim.simulate`, `sim.run.simulate`) gives the write side back-pressure,
  B latency and bytes that land only with their B, the same in both simulators; without
  it the write side is the ideal one every earlier record ran on.
- **Comparing `sim` and `fastsim`:** the random initial-state values differ from the cocotb
  build's (another model), so a design whose cycles depend on them shows it as a
  `sim`/`fastsim` difference. A call's cycles also depend on where its tensors sit (the
  bank model), and a process's host arena only grows: the same call made after other
  sessions has other addresses (the reference unit at 64 x 128 took 872 instead of 810
  cycles). Compare backends at equal addresses.
- **Known limits:** `IN_W = OUT_W = 256`; single input stream (`N_STREAM = 1`), up to 3
  resident operands (`N_OPND = 4`); soft reset only in a kernel built with it (no recorded
  bitstream has it); card `wall_*` includes
  host/PCIe overhead and is never a speed-up claim (`docs/host-overhead.md`).
