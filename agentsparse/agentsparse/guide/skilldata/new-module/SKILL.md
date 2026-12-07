---
name: new-module
description: Add one hardware module (or HLS stage) to the study in the order that keeps it honest - golden function and its test, header, RTL, testbench, walkthrough section, lint, simulation. Use for every module of the contract's module plan, after the contract is approved.
---

# New module: golden function first

The order matters. The golden function is the definition of correct and must exist, and
be tested against the contract's hand-checked example, before any RTL; otherwise the
"golden" model drifts into a copy of whatever the RTL does.

Read the template's worked example before you write anything: `model/sparsify.py`,
`hw/rtl/keep_filter.sv`, `tb/keep_filter/test_keep_filter.py`, `walkthrough.md`. After
you delete it, it is still in the study's first commit:
`git show $(git rev-list --max-parents=0 HEAD):hw/rtl/keep_filter.sv`.

Work leaf first (the module plan's order). Commit after each module passes.

## 0. One job per module: when to make a sub-module

The size ceiling (S10: 120 statements, counted as assignments, branches and instances,
not lines) exists to make you cut a design into named functional units, not to make you
write denser code. If a module is near the ceiling, or you are about to
pack registers into a struct, fold pipeline stages into one `always_comb`, or write a
second paragraph of `Function:`, split it instead. Make a sub-module when any two hold:

- the `Function:` text needs more than two sentences (80 words or more);
- the module keeps several independent pieces of state (a counter, a running maximum, a
  parity flag, a state machine that do not feed each other): four or more;
- one `always_comb` computes the next state of three or more pipeline stages;
- its own level holds fifteen or more instances, processes and logic assigns.

`asp lint` reports a module that shows two of these as **S16** (advisory: listed, never
failing) with the measures it found. Each sub-unit gets the whole treatment of this
skill: its own golden function and test, header, testbench, walkthrough section. The
parent then wires them; its `Function:` names the sub-units instead of describing their
insides, and its walkthrough section is the block diagram. Keep that parent: a structural
module whose children are the parts of one functional block (the `smax` below) is the
shape this rule asks for, and the reader keeps one place that says "this is the softmax".
What is not a sub-unit is a wrapper that only regroups unrelated children to fit a line
count: S10 counts each instance as one statement and allows 200 for a purely structural
module, so wire such children in the parent. Lint notes every non-top structural module
and asks which of the two it is.

**Worked example: splitting a streaming softmax stage.** One module took logits on a key
stream, kept a two-entry logit buffer and each entry's maximum, queued a reference per
entry, raised a running reference on the value side and asked for a rescale, then
computed weights in three stages (read the logit, read the exponent table, shift), all in
one `always_comb` over packed structs, 139 lines and a 161-word `Function:`. Lint's
measures: four signs (161 words, five state groups, three folded stages, fifteen blocks).
The split follows the jobs, and the golden function splits the same way:

| Sub-unit | One job | Golden function | State |
|---|---|---|---|
| `smax_keys` | buffer the logits of an entry and track its maximum; at the entry's last token push `ceil(max / 256)` into the reference queue (`asp_fifo`, inside this unit: the side that fills a queue owns it, and the parent stays pure wiring) | `entry_reference` | buffer half, entry maximum, the queue |
| `smax_ref` | on an entry's first value token, set or raise the frame's reference and emit the rescale shift | `reference_step` | reference, set flag |
| `smax_weight` | per value token: `u = 256 m - y`, table lookup, shift; a 3-stage pipeline with stall | `token_weight` | the three stage registers |
| `smax` (parent) | wire the three | `none (structural)` | none |

Each child's testbench drives only its own streams, so a failure names the job that broke;
the parent's testbench is the old one, unchanged, and `asp equiv` or the old bench shows
the split changed nothing. Write the children leaf first, as below, then the parent.

## 1. Parameters (`model/config.py`)

Every width and size the module uses is a `PARAMS` entry with a comment; computed widths
go in `derive()`. Keep the two `finalize` lines at the bottom. Then
`asp regress --regen --through mirror` rewrites `hw/rtl/gen/params.svh` (never edit it).

## 2. Golden function and test (`model/<unit>.py`, `model/test_<unit>.py`)

- One function per module, named in the module plan. NumPy, integers, explicit widths:
  wrap-around, saturation and sign are written out, not left to Python's big integers.
- Read every size from `config.PARAMS` (`from config import PARAMS`), never a literal.
- First test: the contract's section-1 example, values copied by hand. Then the extremes
  (most negative, all ones, zero, full and empty) and one test per rule in contract
  section 6.
- A pipelined module whose cycle timing matters also gets a timing function
  (`Golden-timing:`, like `stage_timing` in the worked example).
- `asp regress --through golden --no-record` must pass before step 3 (`--no-record`
  until the work is committed: a record on a modified tree is marked dirty).

## 3. Header and RTL (`hw/rtl/<module>.sv`)

Copy the header block of `keep_filter.sv` and fill every tag: `Module`, `Function` (one or
two sentences), `Golden`, `Latency`, `Interfaces`, `Parameters` (the `config.py` names it
uses). A long tag continues on indented comment lines.

- `Interfaces:` lists port groups `<label> [<kind>]: <port>, <port> (<note>)`, separated
  by `;`, one group per line. Kinds: `stream` (valid/ready), `valid-only`, `req/resp`
  (`start ... done`), `pulse`, `static` (held while a job runs), `memory` (address and
  data, no handshake), `level` (meaningful every cycle). Every port but `clk`/`rst_n` is in
  exactly one group; a `stream` group holds one `<s>_valid` and one `<s>_ready`.
  ```
  // Interfaces: threshold [static]: threshold (held while a stream runs);
  //             in [stream]: in_valid, in_ready, in_data;
  //             out [stream]: out_valid, out_ready, out_data, out_keep
  ```
- `Latency:` may lead with a cycle expression lint can evaluate, then free text:
  `Latency: 1 cycle from an accepted input to the output register`,
  `Latency: 2*N_IN + 4 cycles from start to done`, `Latency: 0 (combinational)`. Each name
  in the expression is a parameter, a `localparam` or an input port.

Free prose in `Interfaces:` (the older form) still lints, with a deprecation note; write
the groups. The rules: contract `hardware-style.md`, *Conventions fixed in 0.5*. Then the
body:
`` `include "params.svh" ``; widths as module `parameter`s whose defaults are the
macros (`parameter int DATA_W = `DATA_W`, as in `keep_filter.sv`), used inside as plain
names, and the top passes the macros down (`#(.DATA_W(`DATA_W))`), so a leaf can be
instantiated at a second size or moved into the library unchanged. A clocked block says
when a register loads and from which named value, and computes nothing (S3): `always_ff
@(posedge clk)` holds `if (!rst_n) ... else if (clr) ... else if (inc) ...` chains of
names loading signals, constants, slices, a word of storage `mem[addr]` or a counter step
`cnt_q + C`; a condition or value that needs an operator is an `assign` or `always_comb`
name first; one assignment per register per path (two separate `if`s on one register let
the later one win unseen). A `_d` names a next-state signal where one exists; a stage
register loads its input's name (`s1_q <= prod;`). A state machine is a typed `enum`, one
`unique case (state_q)` with a `default` arm in the block that sets `state_d` (S7).
Storage of at most 1,024 bits is written by index in the module that uses it
(`if (we) rf[waddr] <= wdata;`, never a whole-array copy through `_d`); more goes in a
memory module of its own (one write, byte enables and a read enable if wanted, registered
or combinational reads, an output register after a read and read-valid flags if wanted,
nothing else; contract S9 (d)), a register bank declared as one (unreset only if read
whole), or `asp_ram_sdp` / `asp_fifo`. A package's items are written `pkg::name`; no
`import` (S17). A `ram_style` or `use_dsp` attribute is allowed with a
`// why: <reason>` comment.
Before writing a register slice, FIFO, arbiter, counter, bit count, CDC or AXI block, run
`asp lib find <words>`: a library module (our own, or a vendored PULP cell) is instantiated
from `asp lib snippet <module>`, never copied; the flows add its sources. A vendored cell
resets asynchronously from `rst_ni`: drive it from a flop (lint S15), either the shell's
copy (an input `rst_ni` on the unit top, header group `cell reset [level]: rst_ni
(registered, active low)`; every harness shell connects it) or `asp_rst_bridge` on the
unit's own `rst_n`, never from `rst_n` gated by logic.
Choose the obvious structure over the clever one: the researcher must be able to explain
it from the walkthrough.
A module that selects the top k, or sums or compares a wide value into a decision: read
`idioms.md` beside this file first (two patterns earlier studies needed, with their costs).

## 4. Testbench (`tb/<module>/test_<module>.py`)

- Expected values only from the golden function (rule G5): never recompute them in the
  testbench, never paste numbers the RTL printed.
- Use `agentsparse.flow.tb.Bench`: `start(idle=IDLE)` (the inputs' values during reset),
  `send` / `receive` for streams, `pattern(rng, n, p)` for seeded gaps and stalls
  (checked against the timing function), `reset_mid_activity(job, after_cycles=4,
  idle=RESET_OUTPUTS, inputs=IDLE)` to show reset works while busy, `peek` to read a
  combinational output on the clock grid. `IDLE` and `RESET_OUTPUTS` are dicts you
  define, not framework constants: the inputs' idle values (in the testbench) and what
  each output shows in reset (in `model/<unit>.py`, e.g. `{"out_valid": 0, "out_data":
  0}`), as the worked example does. `Bench` needs a `clk`: a combinational module has
  none, so its testbench drives the inputs, waits `await Timer(1, unit="ns")` and reads,
  as `tb/abs_mag/test_abs_mag.py` in the worked example does. Random values from
  `agentsparse.verify.cases.Cases` (seeded). Recipes: the package's `docs/testbench.md`.
- Every stream `send` / `receive` drives is under the protocol monitor by default
  (`Bench`'s `protocol=True`): valid dropped without a transfer (V1), payload or `last`
  changed while `valid && !ready` (V2, V3) fail the test at their cycle. Name every
  payload field in `receive(fields=(...))` so all of them are watched, and stall each
  output stream (`stall_p` or `stalls`) at least once: an output whose payload depends on
  its own ready (`out_data = out_ready ? data_q : '0`) is caught only under a stall. Do
  not turn it off (`Bench(dut, protocol=False)`) without a `decisions.md` entry saying why.
- The top's testbench calls `report(cycles=outs[-1] - ins[0], elems=n, vectors=n,
  latency_cycles=outs[0] - ins[0])` (`agentsparse.flow.tb`), with the transfer cycles
  `send` / `receive` return. Without `elems=` no `cycles_per_elem` is recorded. Any
  further metric needs a unit, `report(error_rate=(0.93, "fraction"))` (units: results
  contract), or the recording run fails although `--no-record` passed.
- No Makefile: `asp regress` builds and runs it.

Lint is static: Verilator's build can still reject what lint passed. `UNOPTFLAT` (a
false combinational loop through one vector signal) is fixed by giving each logic level
its own signal; keep the result parsable by yosys too (no per-level signals inside a
`generate` block that are then indexed from outside it).

## 5. Walkthrough section (`walkthrough.md`)

A `## <module>` section: **What** (and the golden function), **Why this shape** (the
choice a reader would question, and why), **Timing** (latency and throughput in cycles,
what stalls it). Write for someone who knows a 5-stage RISC-V pipeline but not your unit.

## 6. Check and commit

```bash
asp lint                         # every rule; fix, or ask for a waiver with a reason
asp regress --through sim_rtl --no-record    # hls too: the generated RTL in its wrapper
git add -A && git commit -m "<module>: golden, RTL, testbench, walkthrough"
asp regress --through sim_rtl                # now it records, against a clean tree
```

An S11 "not in verible-verilog-format style" finding carries the command that fixes it:
`(run <formatter> --inplace <file>)`, with the formatter the site config names (it need
not be on `PATH`). Run that command, then lint again.

For a small combinational module, `asp equiv <module>` checks it on every input; worth
it whenever the input space is under about 2^20. It drives every input combination, so
its golden function must accept every combination; if some are unreachable by design,
the module testbench covers the reachable domain instead: say so in `decisions.md`.

For a module with a stream or a counter, write `hw/fv/<module>_props.sv` (copy
`hw/fv/keep_filter_props.sv`: one bind line per stream to the package's
`asp_stream_in_chk`/`asp_stream_out_chk`, `asp_stream_order_chk` for an order-preserving
stage, a shadow model for a counter). `asp prove <module>` proves it (SymbiYosys); the
same file is a live assertion in every simulation. Prove a wide counter at a narrow point
too (`// prove: COUNT_W=8`): no proof reaches the wrap of a 32-bit one.

## When the worked example goes

Once your first module passes, remove the example (`git rm hw/rtl/abs_mag.sv
hw/rtl/keep_filter.sv hw/rtl/kept_counter.sv hw/rtl/sparsify_unit.sv hw/fv/keep_filter_props.sv
hw/fv/kept_counter_props.sv hw/fv/sparsify_unit_props.sv model/sparsify.py
model/test_sparsify.py`, its `tb/` directories and its walkthrough sections; hls:
`hw/hls/sparsify_*`, `hw/rtl/sparsify_hls.sv`, `hw/fv/sparsify_hls_props.sv`,
`model/gen_vectors.py`, `tb/sparsify_hls` and `tb/hls/tb_sparsify_hls.cpp`; `asp next`
prints the command for what is still there) and set `[study] top` in
`study.toml` to your top. Keep `model/config.py` (yours by now).
