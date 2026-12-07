# A unit's memory port outside our shell: adapter design note (partly built)

*A design note. Built since: the generated TAPA top of section 3.2's last item with the
FIFO pair of 3.1 as plain wiring, `asp export rtl --wrap tapa` (`docs/export.md`); not
built: the registered bridge `mp_fifo_bridge`, the reference memory task, the AXI
variant.* What a reusable adapter from an operator unit's memory-path read port to
somebody else's memory would be. The need showed when our attention unit `op_spa` (from a
study not included here) ran as one task of an adapted copy of FlexLLM's decode kernel, a
published TAPA design; that integration's glue stayed with it, outside this repository.

## 1. Why the shell's adapter does not carry over

In our shells the unit's `req_*`/`rsp_*` port (`docs/contracts/harness.md`, "memory-path":
requests of 1..`MAX_BURST` beats that never cross 4 KiB, `req_tag` per stream, responses
of one tag in request order, `rsp_last` on a request's last beat) meets `mp_rd_adapter`,
which turns each request into one AXI4 INCR burst (`ARID` = tag) on a master the shell owns.
A dataflow framework's kernel offers no such master. Measured with TAPA 0.1.20250815 (our
own units in TAPA graphs, software simulation and RTL co-simulation):

- **No AXI master on a custom-RTL task**: a custom-RTL task with a `tapa::mmap` argument
  fails in its stub (`HLS 207-3776`), one with `tapa::async_mmap&` fails to bind
  (`HLS 207-2866`). Every master is in an HLS memory task; our units see only FIFOs (the
  wrapper's `req`/`rsp` words). An operator unit's port through such a FIFO pair works:
  `op_dense_small`'s requests answered by a small HLS memory task (synchronous `mmap`, in
  order, tag and `last`), the call ended on an end-of-call word, bit-exact in both
  simulations.
- **The stub keeps the other task bodies verbatim**: in a graph with `async_mmap` memory
  tasks the RTL task is an HLS placeholder (`<task>_placeholder.h`) that `asp export pack`
  replaces with our RTL and checks (`docs/export.md`, "A TAPA kernel with our RTL"). So
  the memory task can be an `async_mmap` one: long read bursts were measured from it, 32
  beats (1 KiB) at 256 bits with 4 KiB boundaries respected, about one beat a cycle on
  TAPA's AXI memory model (not measured on HBM).
- **Bursts are the memory task's job**: a memory task that reads one beat at a time waits
  out the memory's whole latency per beat, where `op_spa`'s own port asks for bursts of up
  to `MAX_BURST` beats with several requests outstanding (2.2 k cycles per frame on our own
  port model); that costs the unit most of its speed. A bursting memory task with requests
  outstanding on `req`/`rsp` has not been written.
- **No byte strobes**: `async_mmap` writes whole beats (`WSTRB` tied to all ones, no strobe
  field in its write channel); a synchronous `mmap<T>` writes whole elements on a port as
  wide as `T`. A unit that needs a partial-beat write keeps the beat and writes it whole.
- **One word layout on both sides**: glue written by hand with its own word layout makes
  the memory task mirror it; the bridge's words are generated from the slot's widths
  (3.1).

So two landing spots need an adapter: a **FIFO pair** to a memory task the host framework
writes (HLS, a dataflow framework's stream ports), and an **AXI4 master** on a foreign
kernel's own interface (a framework that does allow it, or a plain Vitis RTL kernel with
another shell).

## 2. What exists and can be reused

| Piece | Where | Reused for |
|---|---|---|
| `mp_rd_adapter` | `harness/memory_path/rtl/` | the AXI4 variant unchanged: request -> one INCR burst, `MAX_OUTSTANDING` credits, R beats through `asp_fifo` back as responses (`RREADY` is the FIFO's room, never the unit's ready) |
| `asp_burst_cut` | `harness/lib/rtl/` | when the foreign memory takes shorter bursts than the unit's `MAX_BURST` (a different `MAX_BURST`, page size or outstanding limit, each a module parameter) |
| `asp_fifo`, PULP `spill_register`, `stream_fifo` | `harness/lib/` | the registered boundary on each FIFO side, and the tag FIFO below |
| `op_wr_adapter` | `harness/operator/rtl/` | the write port's AXI variant later (an appender in RTL; the first integration's appender was HLS) |
| `harness/lib/protocol.py` (R1-R5, F1-F5) | cocotb monitor | the checks on both sides of every bench |
| `asp export rtl|cmodel`, `asp lint --profile foreign`, `asp bridge frames check` (frame logs) | this package | carrying the unit and the adapter into the foreign flow, checking the generated top, checking what the foreign simulation logged |

Nothing of the host kernel is reused.

## 3. The interface

### 3.1 FIFO-pair variant: `mp_fifo_bridge` (one job: valid/ready <-> FIFO words)

Unit side: the memory-path port as it is (`req_*` in, `rsp_*` out), `clk`, `rst_n`, plus
`eoc` (a pulse: the call ended; one end-of-call word follows the last request, so a memory
task that loops on words can stop and join).

Foreign side, the FIFO conventions of HLS and dataflow frameworks:

```text
req_din  [REQ_WORD_W], req_full_n,  req_write     to the memory task
rsp_dout [RSP_WORD_W], rsp_empty_n, rsp_read      from it
```

Words, little-endian fields, generated with the slot's widths so the C++ side includes the
same layout (`asp export` would write `mp_fifo_words.h` beside the RTL):

```text
request  word: addr [ADDR_W] | beats [BEATS_W] | tag [TAG_W] | eoc [1]        (72 bits at 64/5/2)
response word: data [BEAT_W] | tag [TAG_W]     | last [1]                     (259 bits at 256/2)
```

The memory task's contract is the memory-path rules (R1-R5) read as words: per request
word, `beats` response words of that tag in address order, `last` on the final one, words
of one tag in request order; a word with `eoc` set carries no request and gets no
response. A framework with a FIFO end-of-transfer bit (TAPA's MSB) keeps it 0 and ignores
it on read.

Inside: a `spill_register` on each side (no combinational path from `req_full_n` to the
unit's `req_ready`, or from `rsp_ready` to `rsp_read`, across the boundary: FIFO
handshakes are not valid/ready, a write that follows `full_n` is that protocol's rule,
and the register keeps the unit's S6 property intact), the pack/unpack as plain wiring,
and the end-of-call word muxed in when `eoc` arrives with no request pending.

Not in it: bursts. The memory task decides how it reads; a **reference memory task** in
HLS C++ (`req` words in, one `m_axi` burst per request, `rsp` words out, II=1, reads of
consecutive requests overlapping, tag carried through) goes with the bridge as a template,
since the single-beat task is where a unit loses its speed. It is foreign-framework code we
would write ourselves (an HLS stage with its own golden model and bench, one per
framework family), not RTL.

### 3.2 AXI4 variant: `mp_axi_master` (one job: our port on a foreign kernel's AXI master)

`mp_rd_adapter` already is this adapter. What a foreign kernel adds:

- **a base offset**: the foreign kernel passes the buffer's address as a scalar argument;
  the unit addresses `cfg_opnd_base[k]`, so the base goes into the unit's operand table
  (the first integration used base 0 with a relative memory task); no adder in the adapter;
- **ID width**: a foreign interconnect may give fewer ID bits than `TAG_W` (Vitis HLS
  masters default to one ID). With one ID every response comes back in issue order, which
  satisfies "per tag in request order", but `rsp_tag` must be restored: a FIFO of the tags
  of issued bursts (depth `MAX_OUTSTANDING`), popped on `RLAST`, tags the beats from its
  head. A second small module, `mp_tag_restore`, used only when the ID is narrower;
- **burst limits**: `asp_burst_cut` in front when the foreign master's maximum burst or
  outstanding limit is lower than the unit's;
- **names and tie-offs**: the foreign packer's port names (`m_axi_<arg>_ARVALID` ...), the
  write channels tied off for a read-only port, `ap_ctrl_hs` around one call. These are a
  generated top, not a module: `asp export rtl --wrap <framework>` would write it from the
  unit's `ports.json` (one template per framework; the wrapper is plain wiring, S10's
  structural allowance).

## 4. Checks

- **Unit side, both variants**: the cocotb monitor's R1-R5 on the unit's port and V1-V3 on
  the streams, in a bench of the bridge alone and in one with `op_spa` behind it.
- **FIFO variant**: a bench whose memory task is a Python model of the contract above
  (random latency 20-100 cycles, random `full_n`/`empty_n` back-pressure, requests
  answered in order, `eoc` last), with F1-F5 on both FIFOs; `asp prove` on a property file
  for the pack/unpack (every field round-trips; no request lost or duplicated across a
  stall; `eoc` only after the last request); the golden model is the field layout.
- **AXI variant**: `AxiReadMemory` presets (the memory-path harness's), one ID and the
  unit's `TAG_W`; with `mp_tag_restore`, responses of interleaved tags must carry their
  tags in issue order.
- **Equivalence**: the unit's response stream behind the bridge plus the reference memory
  task's model equals its stream behind `mp_rd_adapter` and the same memory image, beat
  for beat and tag for tag (fastsim, both kernels; or `asp equiv --seq` on the unit side).
- **In the foreign flow**: `asp lint --files <generated top> --profile foreign` (S6, S14
  over the framework's own FIFOs and AXI pipeline), `asp export cmodel` with the bridge in
  the closure for the foreign C simulation, and `asp bridge frames check` on the frame log
  that simulation writes.
- **Speed**: the cycles per frame of `op_spa` behind the reference memory task in
  Verilator, with a memory latency of 20-100 cycles, against its 2.2 k cycles on our own
  port model, before any link.

## 5. Not covered

The write port (KV append) outside our shell; a clock crossing (the unit and the foreign
kernel are assumed on one clock); several engines sharing one foreign master (our shell's
engine dispatch, `op_eng_*`, would have to come along); a framework that cannot place a
custom-RTL task at all.
