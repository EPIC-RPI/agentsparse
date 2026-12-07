# Exporting a unit for somebody else's flow (`asp export`)

A unit built and checked here sometimes has to run inside
another framework: an HLS or dataflow compiler's kernel, a foreign simulator, a vendor
packer. The first such use (our attention unit as a task of a TAPA-built kernel) took
five hand-written helpers; these commands replace three of them, and `asp lint --files
... --profile foreign` (`docs/contracts/hardware-style.md`) and the raw frame log of
`asp bridge frames check` (`docs/operator-frames.md`) the other two. The design note for
the memory adapter that is still missing is `docs/design/foreign-memory-adapter.md`.

`UNIT` is, in this order: `"<study dir>::<unit>"`; inside a study (`-C DIR` or `--study
DIR`) its operator unit of that name, else its module `hw/rtl/<UNIT>.sv` with what it
instantiates; a framework operator unit (`op_dense_small`, `op_passthrough`,
`topk_matvec`); a harness-library cell (`asp_fifo`) or a vendored one (`fifo_v3`,
`stream_fifo`, `fx_recip`). `--set K=V` gives an operator unit's build parameters (its
headers are rendered for them) or per-call ones (the example's call carries them); for a
study module the study's `params.svh` (and a harness header that follows it)
is rendered at that point into the export's build directory, ahead of the committed one,
checked as the flow checks a point (an unknown name, or a header the study's own script
generates whose parameters the point changes, is refused), and the manifest's `params`,
`requested` and `notes` record it. Before, a module export took no `--set`, so a kernel
exported its unit from a clone with `model/config.py` edited.

**Macros of an inlined export**. With `--inline`, every macro the study
defines (in its headers, the include guard among them, and in its own sources) is renamed
`<STUDY>__<NAME>` inside the study's exported files, the prefix being `study.toml`'s
`[study] name` (in a study named `lin`, `` `NP`` becomes `` `LIN__NP``), so two units of one study
carry the files they share byte for byte; vendored and library files are left as they are,
so two units can carry the same library cell. Kept as they are, and listed with the reason
(`macros_kept`): a study macro that a file left untouched (a vendored or library source or
header) tests or uses, such as an assertion switch, and one defined as an overridable
default (`` `ifndef X `define X <value> ``), which a `+define+` on a tool's command line must
still reach; such a name is left to the pack's check. The manifest also lists the renaming
(`macro_prefix`, `macros_renamed`), every macro the exported files still define (`macros`,
name to every definition, those under the branches of an `` `ifdef`` included) and every
include guard with the sha256 of the text it guards (`guards`; a guard after a
`` `timescale`` line counts). Not renamed: a macro name inside a comment or a string is
rewritten too (printed text only; macros are not expanded in strings), and an
SV-2023 `` `ifdef (A && B)`` expression is not read. Why: a tool that reads a
project's files as one compilation unit (Vivado, `tapa pack`) keeps macros from file to
file. Two studies' exports inlined their `params.svh` under the one guard `PARAMS_SVH`:
the second study's macros were never defined, its files did not parse and fell out of the
packed `.xo`; the two also defined `ACC_W` (64 and 48) and `LANES` (32 and 64), so with
distinct guards the file read last would have set the other study's widths without a
message. `asp export pack` refuses exports that define one macro two ways, put one guard
around different text (one shared header twice is fine), come from two studies (or one
study at two commits) under one prefix, or predate the table. Before the prefix was the
study's, it was the top's (2026-11-27, first version): two units of one linear-layer study,
`l4_eng` and `l4_unit`, then differed in 14 of the 18 files they share and could not be
packed together.
`--out DIR` must be new, empty or an earlier export (which is replaced).

## `asp export rtl UNIT --out DIR [--inline]`

The closure is what Verilator reads, not a file glob: the unit's sources and every
directory a header may come from go to `verilator --json-only`; the files it read and the
modules and packages of the elaborated design decide what is written.

| Path | Holds |
|---|---|
| `rtl/` | the sources, flat (with `--inline`: every `` `include`` replaced by the file, between marker comments; an include not found on disk, such as `uvm_macros.svh` under an `ifdef` never taken, is left as written and listed) |
| `include/` | the headers at the paths their directives name (`common_cells/assertions.svh` keeps its directory), the generated ones (`params.svh`, `mp_params.svh`, ...) among them; absent with `--inline` |
| `data/` | files a source reads with `$readmemh`/`$readmemb` (a literal path or a parameter's string default: `fx_recip`'s `recip_rom.hex`); the manifest says an instance may override the path |
| `LICENSES/` | the licence file of every vendored repository a file comes from |
| `files.txt`, `filelist.f` | compile order (packages first, each after the packages it names; every module after the modules it instantiates; the top last); `filelist.f` adds `+incdir+include` |
| `ports.json` | the top's ports (name, direction, width from Verilator's width-resolved tree), its header's `Interfaces:` groups and its valid/ready streams |
| `manifest.json` | the unit, its kind, the study and both commits (`-dirty` when the tree has changes; for the study, untracked sources count, and `study_changed` names them), the study's `framework_pin` (and `framework_off_pin` when the pin only warns), `params` (every `` `define`` of the packaged `params.svh`, read from the file), `requested` (the `--set` values) and `per_call`, `generated` (each generated header of the study and how it was checked), every file's role (`source`, `header`, `generated header`, `data`), origin (`study`, `agentsparse`, `vendored` with repository, URL, tag and commit, or `external`), licence and sha256 (and the source's sha256 when the copy differs), sources given but unused, and `check` |

`check`: Verilator elaborates the exported files alone (`verilator --lint-only -DSYNTHESIS
--top-module TOP -f filelist.f` in `DIR`, errors only), so the export is self-contained;
a failure is exit 1. `--no-check` skips it. Exit 2: an unknown unit, `--set` where it does
not apply, a directory that is not an export.

**What an export vouches for** (`agentsparse/export/vouch.py`). Before anything is packaged, a study's unit or module is held to
the checks `asp regress` holds a run to, and each refusal is exit 1 with the repair:

- the committed `hw/rtl/gen/params.svh` equals the render of `model/config.py` (the rule
  of `flow.params.mirror_check`, read only: the export never writes into the study); the
  harness header and the slot headers (`op_params.svh`, `mp_params.svh`, the write
  port's) are what the framework writes, in every macro the closure uses; at a `--set`
  point, `config.py` applies the overrides itself;
- a header the study's own script generates (another file under `gen/` or marked
  `GENERATED`, such as `exp_rom.svh`) cannot be rendered at another point by asp. At a
  point whose parameters differ from the base ones the export is refused unless
  study.toml declares what the header is made of, `[gen] depends = { "exp_rom.svh" =
  ["EXP_W", "EXP_F"] }`, and then only when one of those changes (`--set D=64` passes,
  `--set EXP_F=7` is refused: change `config.py`, regenerate, commit, export at the base
  point). The declaration must be a table of lists of the study's parameter names (`[]`:
  independent of every parameter); anything else is refused with a message. A header
  counts as generated when it is under `gen/` (at any depth) or its first five lines say
  "generated" or "do not edit" in any case. `asp deploy build` is to share this rule
  once its flow change lands (not merged at the time of writing). At the base
  point the header is listed as the study's own (its own test vouches for it);
- `[study] framework` refuses an export on another framework commit, as it refuses a
  record (`framework_pin = "warn"`: exported, marked `framework_off_pin`);
- the parameters are read back from the packaged `params.svh`: every requested build
  parameter must be there at its value, and for a study unit every parameter at its value
  at the point (derived ones included). A unit whose headers stop following `--set` is
  an error, not a manifest that repeats the request. Only `params.svh` is read back: a
  hand-written header that redefines one of its macros later in the compile is not seen;
- a non-empty `ASP_PARAMS` in the environment is refused: its values would reach the
  rendered headers without being in `requested` (`--set` is the only way to name a
  point). To be replaced by the flow's own environment rule.

Not checked: that a record exists at the exported point, or that the files' hashes match
the last passing regression (the manifest's hashes are of what was packaged). The
manifest's `complete` says the directory was fully written (it is `false` from the moment
an export starts until its last file is down); it does not say the checks passed, which
is `check.ok` (a refusal above leaves at most the `complete: false` stub).

A packer with no include path (`tapa pack --custom-rtl`, an XO) takes `--inline` and the
directory `rtl/`. The study's visibility is recorded; exporting a private study's unit is
the caller's decision.

Measured on a scratch clone of a paged sparse-attention study (its operator unit `op_spa`):
`asp -C <clone> export rtl op_spa --out DIR` writes 35 sources (25 of the study, 8
harness-library cells, 2 PULP cells), 4 generated headers and
`common_cells/assertions.svh`, licences Apache-2.0 and SHL-0.51, check passed, in about 2 s.

## `asp export rtl UNIT --out DIR --wrap tapa [--task NAME] [--stream LABEL=NAME] [--detached | --call frames]`

*Added 2026-11-24; the shell, the modes, the task headers, the simulation body
and `asp export pack` added 2026-11-27, after a probe ran our units as tasks of TAPA graphs
by hand.* The top a TAPA task's custom RTL needs around the unit
(`agentsparse/export/tapa.py`; design note `docs/design/foreign-memory-adapter.md`,
section 3.1). Written beside the closure:

| File | Holds |
|---|---|
| `rtl/<task>_core.sv` | the wrapper (SystemVerilog): FIFO faces, `ap_ctrl_hs`, scalars |
| `rtl/<task>.v` | the task's module: a Verilog-2001 shell with TAPA's own port list (non-ANSI ports, as `tapa compile`'s template declares them) around the core, last in the compile order and the top the check elaborates |
| `tapa/<task>_words.h` | the FIFO word layout and the task's C++ declaration |
| `tapa/<task>_task.h` | the task's definition for a graph, TAPA's custom-RTL form (`[[tapa::target("ignore")]]`); its body runs the Verilated RTL in software simulation |
| `tapa/<task>_placeholder.h` | the same task as an HLS placeholder that touches each port once, for a graph that also has `async_mmap` tasks (below) |
| `wrap.json` | ports and layouts; `manifest.json` key `wrap` |

Why a shell named `<task>.v`: TAPA's pack replaces template files by name, runs its port
check on `.v` files only, and its Verilog parser takes no SystemVerilog ports. Before
2026-11-27 the wrapper was `<task>.sv`: it sat beside the template `<task>.v` (two modules
of one name in the project; which one the `.xo` kept was Vivado's choice) and the port
check never ran.

`--task` names the module (default `<unit>_tapa`), `--stream in=frame_stream` the FIFO
argument of a stream (default its label). The form of the call:

- **call** (the default): the unit's own `start` and `done`, one call per `ap_start`
  (below);
- **`--detached`**, a free-running unit with no start/done, invoked
  `.invoke<tapa::detach>(...)`: no call state at all. `ap_ready = ap_start`, `ap_done` 0,
  `ap_idle` 0; the input FIFOs are read only while `ap_start` is high (TAPA sets it at the
  first kernel start and holds it until reset); the scalars go straight to the unit, not
  latched (TAPA writes them once from the control registers);
- **`--call frames`**, a free-running unit called for a number of frames: a scalar
  `cfg_frames` (the unit's own when it has one, else the wrapper's); `ap_ready` with the
  accepted `ap_start`, scalars latched then; each input stream read up to its
  `cfg_frames`-th word with `last` set and not a word further, the output written up to its
  own `cfg_frames`-th `last`, and `ap_done` for one cycle once both are reached (0 frames:
  done at once). So a call takes no word of the next call's input and leaves none of its
  own, whether the unit's output frame ends before or after its input frame's `last`. The
  form is refused for a unit it cannot bound: more than one output stream (or an output
  without `last`), or an input without `last`. It holds for a unit that turns N input
  frames into N output frames and is empty between them; a unit that holds words past its
  output frame's `last` would still carry them into the next call, and only a bench over
  several calls shows that (below). *In an earlier version* the inputs were read for
  as long as the call ran and the call ended on the output count alone: a one-register unit
  called for 2 frames took the first word of a third into its register in the call's last
  cycle; the next call emitted it first, did not end, and the one after it was not
  accepted.

Which form for a unit with no per-call state (the lane group of the decode kernel, most
element-wise units): `--detached`. The wrapper adds no call state and the graph needs no
frame count. The unit's pipeline and any partial frame do carry across kernel calls (no
reset between them); that is safe only because its frames delimit themselves with `last`,
so a frame that straddles two calls is still one frame. The cost is that the graph cannot
wait for the task (it never reports done), so the consumer counts what it reads, and its
scalars are not per call. `--call frames` is for a graph that must know the task finished
(a joined task that ends on a count, as the kernel contract's calls do). Both checked
against TAPA's invocation semantics (read from its generated `<Top>_fsm.v`; run on this
host in software simulation and RTL co-simulation, 2026-11-27): `ap_start` held until
`ap_ready` (both forms accept at once); `ap_done` sampled every cycle, so one cycle is
enough; `ap_idle` not used by TAPA; a joined child started once per kernel call; for a
detached child `ap_start` a register set at the first start and held until reset, its
`ap_done`/`ap_ready`/`ap_idle` left unconnected; the kernel's `ap_rst_n` wired straight to
each task, active low (the unit's synchronous active-low reset fits); FIFOs first-word
fall-through with registered `empty_n`/`full_n` (read = valid and ready, write = valid and
`full_n`, combinational from the flags: fits); the peek ports the same FIFO's head (unused,
`peek_read` tied 0).

**A bundle of streams**: a header group `[stream x N]` (hardware-style
I2: N streams in one packed port group, bit k of valid and ready and slice `[k*W +: W]` of
each payload port) becomes N FIFOs, `<fifo>_<k>` for k = 0 .. N-1 (`--stream w=wb` names
them `wb_0`, `wb_1`, ...; `--stream w_1=...` names one), each a stream of its own: its own
word (`W` bits of each payload port, `*_data` first, then `last`), its own `_s_read`
driving bit k of the unit's ready, its own argument in the task's declaration, its own
FIFO in the software-simulation body and the shell, checked by the pack like any other.
N is the valid's width at the export's point (the parameter's value); a payload port that
is not N slices of one width is refused. `--call frames` counts frames on exactly one
output, so a unit with an output bundle is refused there (its input bundle elements are
each read to their own `cfg_frames`-th `last`); `--detached` takes any bundle. Measured
2026-11-27: the linear engine's kernel task (`l4_eng` of a linear-layer study, NP = 2) exported
`--detached --stream w=wb` has the istreams `c`, `x`, `wb_0`, `wb_1` and the ostreams `t`,
`o`; under `asp harness stall --detached --calls 2` (every FIFO stalled on its own,
two sessions with no reset, the second call's expected words its own) it passes at stall 0
and 0.3, and in a TAPA software simulation with one weight-reader task per lane it equals
the study's golden for one and for two sessions, a flipped weight bit of lane 1 failing.
Refused by the wrap: a member of the group whose declared range
does not name N (a port every stream shares, sliced unseen when its width happened to be a
multiple of N: move it to a group of its own); a stream whose valid or ready is wider than
one bit and is not declared a bundle (before, one FIFO with a 1-bit valid on the wide port,
and the export's own check passed); a valid whose width is not the header's N at the
export's point (a number, or the parameter's value); two FIFOs of one name; a bundle of the
memory-path port (`req`, `rsp`).

How it relates to a kernel layout file's streams (`agentsparse/kernel`, `[[stream]]`): a
layout stream's `count` is meant to be the same bundle, N lanes of the stream between the
same two units (element k, the FIFO `<fifo>_<k>`); it is evaluated at the layouts' values
and emitted as `<P>_S_<STREAM>_N`, but nothing yet compares it with a unit
header's `[stream x N]`. A stream family (a list of units on one side, `<name>_<unit>`) is
one stream per distinct unit, not a bundle; the two do not combine in one entry.

**Reset per call, in simulation only.** TAPA resets a task with the kernel, not between
calls: on the card a joined task carries whatever a call left (a word in a register, a
word unread in a FIFO) into the next one. Both TAPA simulations start each call from
reset: its RTL co-simulation runs one `tapa::invoke` per simulation, and the generated
software-simulation body (below) builds a model out of reset per call unless built with
`-DASP_SIM_KEEP_STATE`. So neither shows a call that reads past its own words or stops
short of them. That property is checked by a bench over several calls without reset:
`tests/test_tapa_frames.py` (the frames wrapper on a one-register unit and on a unit whose
output frame ends before its input frame's `last`, two and three back-to-back calls, a
0-frame call, under seeded FIFO gaps) and `asp harness stall --calls N` on any task
(`docs/harnesses.md`).

| Unit side | Task side (TAPA's stub ports) |
|---|---|
| `clk`, `rst_n`, `start`, `done` | `ap_clk`, `ap_rst_n`, `ap_ctrl_hs`: `ap_ready` with the accepted `ap_start`, the unit's `start` the next cycle on registered scalars, `ap_done` one cycle with the end-of-call word, `ap_idle` between calls |
| an input stream `<p>_valid/_ready/_data/...` | istream `<p>`: `<p>_s_dout/_s_empty_n/_s_read` (+ peek ports, unread); valid = `empty_n` while the call runs |
| an output stream | ostream `<p>`: `<p>_s_din/_s_full_n/_s_write` (+ `<p>_peek`); ready = `full_n` |
| memory-path read port (`req_*`, `rsp_*`) | ostream `req` (addr, beats, tag, eoc: 72 bits at 64/5/2) and istream `rsp` (data, tag, last: 259 bits at 256/2) to a memory task of the TAPA design; one end-of-call word (`eoc` set, the rest 0, no response) after `done` |
| `cfg_*` inputs (at most 64 bits) | scalars of the same names; the operand table as `cfg_opnd_base_<k>` (64 bits) and `cfg_opnd_bytes_<k>` (32 bits) |

A word packs the stream's payload ports little-end first, `*_data` first, then in port
order; TAPA's end-of-transfer (EoT) bit sits above each word. The wrapper drives it 0 on
every word it writes (it never closes an ostream). On an istream, a word with it set (the
token a producer's `close()` writes) is read and dropped while a call runs, never handed
to the unit as data, and never read between calls (it waits in the FIFO for the next
call): a producer may close its stream after each call or never. It must not close it
before the call's last frame: the dropped token does not end the call, the unit waits for
words that never come, and nothing reports it (the call hangs until the TAPA design's own
timeout, if any). (Until 2026-11-24 the
bit was ignored, so a closing producer's token became the next call's first data beat:
64 output bytes for 32.) An input that is neither (a debug select) is refused; unit outputs that are neither are left open and
named. `asp export cmodel UNIT --wrap tapa --run-example` builds the wrapper's model and
runs the golden call through FIFO models on its ports (`tapa_example.cpp`: input FIFO
with random empty spells, output FIFO drained with random full spells, a memory task model
answering each request 8 to 16 cycles later in request order, the request FIFO with
random full spells and held full from a call's last output word until `ap_done` (so the
end-of-call word meets a full FIFO), every FIFO checking that it is never read empty or
written full, input words queued before `ap_start` left unread until the call starts,
nothing written between `ap_done` and the next `ap_start`, `ap_idle` never before
`ap_done`, the scalars changed once a call is accepted, the end-of-call word last and
every request answered). `call.txt` may add `calls N` (the same call N times back to
back, 0 to 3 idle cycles between them, the next call's words queued meanwhile) and `eot 1`
(a closing producer: an EoT token after each call's words, queued with them in even calls
and only after `ap_done` in odd ones); the merge test runs four calls with `eot 1` on
three seeds.
Measured 2026-11-24: `op_passthrough`, `op_dense_small` (5 requests) and `topk_matvec`
(2,816 requests) equal to the golden; `op_spa` on a scratch clone at its linked tag
(`--task attn_task`): 4224 output bytes, 45 requests, end-of-call word last, equal
to expected.bin (the cycle count, about 2,200, was measured before the example began to
fill the input FIFO ahead of `ap_start`, which changes the schedule; not re-run since).

Not covered (smallest useful part of the design note): no register stage on the FIFO side
(the note's `spill_register`s: the unit's paths reach the FIFO ports combinationally, as in
the hand-written wrappers), no reference memory task in HLS C++ (the note's burst task; the
model here is C++ for the example only), no AXI-master variant (and none is possible:
below), no write port, one engine, one clock. The X2/X4 wrapper derived `cfg_frames` and the
operand size from the host kernel's own scalars; the generated one takes the unit's scalars
as they are, so the TAPA side computes them.

## A TAPA kernel with our RTL: `asp export pack WORK --export DIR ... --out KERNEL.xo`

The steps for a graph whose tasks are HLS C++ and our RTL (measured on
this host with TAPA 0.1.20250815, Vitis HLS and Vivado 2023.2):

1. Export each RTL task: `asp export rtl UNIT --wrap tapa --task T [--detached | --call
   frames] --inline --out EXP_T` (TAPA's pack has no include path: `--inline`), and its
   model: `asp export cmodel UNIT --wrap tapa --task T [same form] --cxx /usr/bin/g++ --out
   CM_T` (the compiler `tapa g++` runs, so the objects link).
2. In the kernel's `.cpp`, `#include "T_task.h"` (or `T_placeholder.h`, below) before the
   top and invoke the task as its `T_words.h` says (`invoke<tapa::detach>` for a detached
   one). `tapa compile ... -f kernel.cpp --cflags -IEXP_T/tapa` (one `--cflags` per
   directory).
3. Software simulation with the real RTL: `tapa g++ kernel.cpp host.cpp` plus, per task,
   `CM_T/tapa/T_sim.cpp`, `-ICM_T/tapa -ICM_T/cmodel -ICM_T/cmodel/obj` and the model's
   objects (`agentsparse.export.tapapack.sim_args(CM_T)` gives them, absolute;
   `sim_build` runs it; several RTL tasks link one model each, the Verilator runtime once).
   `T_sim.cpp` steps the Verilated wrapper one clock at a time against the TAPA streams:
   each FIFO's head (its end-of-transfer token as the EoT bit) onto `*_s_dout` and
   `*_s_empty_n`, `full()` onto `*_s_full_n`, the read and write strobes taken before the
   edge and applied after it, `ap_start` as TAPA drives it, until `ap_done` (a detached
   task runs on; TAPA leaves it). TAPA's `empty()`/`full()` yield to its scheduler, so the
   cycle loop does not starve the other tasks. It is the RTL, not a model of it; but its
   back-pressure comes from TAPA's thread scheduling, not from a seed, so a bug that needs
   a particular stall pattern shows only by chance: that is `asp harness stall`'s job
   (step 6). Built with `-DASP_SIM_KEEP_STATE` (`sim_build(..., keep_state=True)`) each
   joined RTL task keeps one model for all kernel calls, reset once, as on the card (a
   detached task gets a model per kernel invoke either way); the merge test runs three
   calls so.
4. `asp export pack WORK --export EXP_T ... --out kernel.xo`: on a fresh copy of the work
   directory (TAPA's `pack --custom-rtl` keeps an earlier pack's files for good), each
   task's RTL staged (a custom-RTL task: the shell as `T.v` over its template; a
   placeholder: its generated `T.v` and `T_*.v` removed after their ports are compared
   with ours, the shell as `T.sv`, since a `.v` of a task with no template stops TAPA's
   port check), `tapa pack` run (a host slot), then the `.xo` **checked**: its RTL in one
   flat `src/` (files are named by base name, and two of one name fail); every exported
   file in it byte for byte; every module defined once, and each module the exports
   define in its own file; each task's module once; no placeholder RTL left; no RTL file
   that neither the compile nor the exports gave; the shell's ports the template's or the
   placeholder's. A work directory `asp floorplan apply` wrote is packed as it is
   (apply, then pack): the files apply recorded writing (`asp_floorplan/report.json`
   `written`, by sha256) are known, the rest must be the compile's (`docs/floorplan.md`).
   `--check-only` needs no `--out`. Refused before the pack: a work directory whose `hdl/` already holds RTL
   `tapa compile` does not write (SystemVerilog, or a file defining one of the exports'
   modules: an earlier hand `tapa pack --custom-rtl` leaves such files there for good),
   an export file whose sha256 is not its manifest's or that its manifest gives none for,
   a port list that is not TAPA's, a parent scalar wired to two ports of one task, and an
   `--out` inside a study (the pack writes a copy of the work directory, the staged RTL,
   its log and record beside the `.xo`). Anything else that does not hold fails, exit 1 or
   2 with the reason. The sha256 check is against accidents, not a seal: an export whose
   manifest was edited along with its files is not caught by the manifest itself.
   *In an earlier version* only the task's own module was counted, so a stale second
   definition of the unit or of `T_core` in another file passed.
   `kernel.pack.json` beside the `.xo` records the result with every file's sha256.
   **Every module the kernel instantiates must be defined in it**: a textual
   scan of the compile's `hdl/` with the staged units (before `tapa pack`, so a refusal
   costs nothing) and of the `.xo` after it, for `name [#(...)] instance (` outside
   comments, strings and attributes, against the modules the files define. Missing names
   are refused, with the reason when a name passes 255 characters: Vitis HLS writes no file
   for such a module (two memories of a template stage's static locals under TAPA's stream
   types came to 259 characters; `tapa compile` and `tapa pack` both succeeded and only a
   co-simulation's elaboration found it). The scan cannot see an instance whose module
   name comes from a macro; it reads generate blocks like any other text. A vendor
   primitive or IP the tool supplies (none in the kernels packed so far) is named with
   `--extern MODULE`, not guessed. `--check-only` runs the checks before the pack without
   packing (right after `tapa compile`).
   A TAPA pitfall (TAPA 0.1.20250815, 2026-11-28): in `tapa::stream<T, D> a("a"), b("b");`
   only the first stream gets its depth (`graph.json` shows `b` with none), and the top
   fails late with "externally connected fifos should have one direction". Declare one
   stream per statement.
5. RTL co-simulation: `./sim --bitstream kernel.xo` (TAPA's tools on `PATH`: it runs
   `tapa-fast-cosim`).
6. Before a link, each RTL task under back-pressure and over several calls without a
   reset: `asp harness stall EXP_T/<compile order> --top T [--detached] [--calls N]
   --stream NAME=FILE ...` (`docs/harnesses.md`; the stream files hold one call's words;
   `--detached` runs two batches by default, the second after a gap). Measured on the
   linear-layer study's lane group, both forms, one call: pass at stall 0 and 0.3 (1297
   to 1853 cycles for 6 frames), the planted fault a mismatch.

**The placeholder form**, for a graph that also has `async_mmap` tasks (the kernel's case:
its memory tasks burst through `async_mmap`): TAPA's `ignore` stub keeps every other task's
body verbatim and an `async_mmap` invoke does not compile there (`HLS 207-2866`); with
`T_placeholder.h` the RTL task is an ordinary HLS task whose body reads each input once and
writes each output once (so its generated module has every port), and `asp export pack`
puts our RTL in its place.

Measured 2026-11-27 (all on this host, our own units): the lane group of a linear-layer
study (`l4_unit`, 15 modules) detached and called for 6 frames, between HLS tasks on `mmap` and,
in the placeholder form, between `async_mmap` reader and writer tasks: bit-exact with the
study's golden in software simulation and in RTL co-simulation, a planted fault (three
flipped bits of one weight beat) failing in both; `asp export pack` 22 s, co-simulation 30
s, `tapa compile` 39 s. The merge test (`tests/test_tapa_flow.py`) runs `asp_fifo`
detached and a small frames-mode unit in one graph in software simulation, one call and
three calls with the RTL kept across them (about 20 s); its nightly half compiles, packs
and co-simulates it (about 2.5 minutes).

TAPA 0.1.20250815's defects this flow works around (found by the probe, 2026-11-27):

On T1 below: the check was run on real `graph.json` files only for graphs without the
collision (three of the framework's own and eight of the probe's: nothing reported) and on
one of them edited to wire one parent scalar to two ports of a task (named). The probe's
own failing graph was not kept, so how TAPA records a literal or a constant argument
there has not been seen.

| | Defect | Here |
|---|---|---|
| T1 | one parent scalar passed to two ports of one task declares one wire twice in the generated top (the co-simulation fails to elaborate; `tapa pack` does not notice) | `asp export pack` refuses it from `graph.json`, naming the ports: give each port its own top-level argument (an operator unit's operand table is ten scalars, each its own argument) |
| T2 | `--custom-rtl` replaces by file name only; its port check skips `.sv` and its parser rejects SystemVerilog ports | the shell `T.v` |
| T3 | the `ignore` stub keeps the other task bodies; with `async_mmap` tasks it does not compile; splitting the task into its own file crashes `tapacc` | the placeholder form |
| T4 | a custom-RTL task with an `mmap` or `async_mmap` argument does not compile (`HLS 207-3776`, `207-2866`) | none: an RTL task cannot own an AXI master; memory goes through an HLS memory task and FIFOs (the memory-path port's `req`/`rsp`) |
| T5 | `pack --custom-rtl` copies into `work/hdl` for good: a second pack still carries the first one's files | pack on a fresh copy; a work directory an earlier hand pack already polluted is refused |

Limits measured with it: `async_mmap` writes whole beats (`WSTRB` tied to all ones; its
write channel has no strobe field), so no TAPA memory task issues a byte-strobed write on a
wide master; a synchronous `mmap<T>` makes a port as wide as `T`. Long read bursts work
from an `async_mmap` task (32-beat bursts at 256 bits, 4 KiB boundaries kept, about one
beat a cycle on TAPA's AXI memory model; not measured on HBM). The exported `.sv` files
compile in xsim with only "no timescale" warnings. Not exercised: several kernel calls in
one TAPA co-simulation (each `tapa::invoke` is a new co-simulation, from reset; the
software simulation can keep the RTL across calls, above), TAPA's Verilator
co-simulation backend (not in this version), a floorplan of a graph with RTL tasks.

## `asp export cmodel UNIT --out DIR [--run-example] [--cxx COMPILER] [--no-build]`

The same closure (written to the same `DIR`) built by Verilator (`--cc --exe --build`,
through `hwtools.launch`) into a C++ model:

- `cmodel/asp_model.h`: `asp::Model<asp_gen::Unit>`: `reset(cycles)`, `step()` (one clock:
  agents drive, eval, agents sample, edge, agents commit), `get`/`set` (ports up to 64
  bits by name), `get_bytes`/`set_bytes` (any width, little-endian bytes), `ports()`,
  `cycle()`; stream helpers `asp::Source` (feed beats, `push_frames` marks `last` per
  frame), `asp::Sink` (collect beats, a ready pattern) and `asp::MemoryPort` (the
  memory-path read port served from memory regions: requests answered in order, one beat
  per cycle after a latency, `last` on each request's last beat, a read outside the
  regions throws). Inputs are set before the evaluation that precedes the edge and never
  in response to an output of the same cycle, so the valid/ready contract holds.
- `cmodel/asp_ports.h` (generated): every port bound by name to the Verilated member, the
  clock (`clk`, `ap_clk`, `clock`, `aclk`) and the reset with its active level (by name:
  `rst_n` low, `ap_rst` high).
- `cmodel/example.cpp`: for a unit with the operator slot's ports, a harness that runs one
  call from files in a directory (`call.txt`: `cfg_user`, `cfg_frames`, `frame_bytes`,
  `opnd K BASE BYTES`, `region BASE FILE`, `latency`, `max_cycles`; `in.bin`; optional
  `expected.bin`), writes `out.bin` and exits 0 only when it equals `expected.bin`; for any
  other unit one that resets, steps and prints every port.

`--run-example` (operator units) writes one golden call of two frames to `DIR/example/`
(two since 2026-11-24, so a unit's frames-in-flight path runs; the unit's `workload` hook
at two frames, else seeded random operands; resident operands page-aligned
from 1 MiB, laid out as the shell lays them out; the golden output as the shell would
write it), runs the binary on it and records the result (an output that differs is
reported with its first differing byte, exit 1): on the clone above, at one frame,
`op_spa`: `done after 2115 cycles, 4224 output bytes, 45 requests, equal to expected.bin`
(8 s build); with `--set DENSE=1`: 3949 cycles, 126 requests, equal; the framework units
`op_dense_small`, `op_passthrough` and `topk_matvec` equal too.

A foreign simulator links `cmodel/obj/V<top>__ALL.a`, `cmodel/obj/verilated.o`,
`cmodel/obj/verilated_threads.o`, `-lpthread -latomic`, compiled `-std=c++17` with `-I
cmodel -I cmodel/obj -I <verilator>/include -I <verilator>/include/vltstd`
(`manifest.json`, `cmodel.build`: `link`, `include_dirs`, `compiler`), and calls `step()`
once per clock from its own loop, as `example.cpp` does. The objects must be compiled by
a compiler whose C++ runtime the foreign simulator links: `--cxx /usr/bin/g++` builds them
with the host compiler (Verilator's makefile otherwise uses its own, the conda one in the
`asparse-hw` environment, whose objects a system `g++` 8 link rejects). Measured: built
with `--cxx /usr/bin/g++`, the example linked by hand with that `g++` and the link line
above runs the golden frame equal.

Not covered: the model starts from Verilator's default initial state (zeros; `asp regress`
randomises registers: the example binary passes its arguments to the context, so
`+verilator+rand+reset+2 +verilator+seed+N` does it there), with no trace (add `--trace`
to the command in the manifest), and the
example's memory answers in request order with a fixed latency and no back-pressure on the
output (`asp::Sink::ready_pattern` sets one).
