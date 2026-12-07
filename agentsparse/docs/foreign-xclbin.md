# Any xclbin on the card: `asp xclbin info | check | run | record`

Our bitstreams come with a build directory, a `build.json` and a runtime that knows their
registers. An xclbin from elsewhere (a published accelerator, a colleague's link) comes
with none of that. These three commands read one, say whether it can load on the card as
the card is now, run one of its kernels from a small job file, and leave a record of the
run. They wrap the vendor tools (`xclbinutil`, `xbutil`, the XRT native API); nothing of
the foreign design is needed but the xclbin and the input images.

## `asp xclbin info FILE`

One `xclbinutil` call (`--info`, plus the `SYSTEM_METADATA` and `EMBEDDED_METADATA`
sections) and one `xbutil examine`:

- the xclbin's UUID and sha256, the platform it was linked against and that platform's
  **interface UUID**;
- **whether it loads on the card now**, and why (below);
- the clocks, requested and achieved; the kernel clock marked (a link that missed timing
  scales it down, for example 300 MHz requested and a lower frequency achieved);
- **resources**: the routed use of the dynamic region (kernels and the platform's dynamic
  part) when the xclbin carries it. v++ 2023.2 writes it (`SYSTEM_METADATA`
  `platform.dynamic_used`); a 2022.2 link does not, and then the command says so. There
  is no per-kernel split in either case;
- each kernel instance: every argument with its index (what `set_arg` takes), register
  offset, kind (buffer or scalar), C type, size, and the memory it is connected to
  (`HBM[5]`, `bank1 (DDR[1])`); the memories in use.

- **warnings** on what a pointer-argument run would trip on: register declarations that
  overlap (setting one argument overwrites another), scalars declared in the control block
  (0x0-0xf: `ap_ctrl`, GIE, IER, ISR are registers, not arguments), buffer arguments with
  no address register (offset 0: the kernel addresses that memory itself), a port listed
  twice in the kernel description or an argument's port missing from it, and buffer
  arguments connected to every bank of a kind (XRT puts each such buffer in the first
  bank with room, whatever bank the kernel means). Each says what to do in a job
  ("Closed kernels" below).

`--json` prints the whole view; `--no-card` skips `xbutil`.

## `asp xclbin check FILE`: loadable by interface UUID

An xclbin loads when one interface UUID it was linked against is an interface UUID the
card's shell exposes. The names are not compared: our U280 runs shell
`xilinx_u280_gen3x16_xdma_base_1` and every bitstream for it is linked against platform
`xilinx_u280_gen3x16_xdma_1_202211_1`. Different names, same interface
(`fb2b2c5a19ed63593fea95f51fbc8eb9`); a check by name would refuse all of them. The card's
interface UUIDs come from the driver (`/sys/bus/pci/devices/<bdf>/interface_uuids`, what
it compares on a load), else from the installed shell's `partition_metadata.json` found
by the card's logic UUID. Exit 0 loadable, 1 not, 3 when the card could not be read.

`info` and `check` only read: `xbutil examine` opens no device context and loads
nothing, so they do not take the card lock.

## `asp xclbin run JOB.toml`

A job file names one kernel run: the xclbin, the kernel, a file (or several, at offsets)
for each buffer argument, the scalar arguments, which buffer ranges to read back to which
files, what those files must equal, and where the record goes. The full format is in the
docstring of `agentsparse/foreign/job.py`; a short one:

```toml
xclbin = "/path/to/grid_scan.xclbin"
kernel = "GridScan"
timeout_s = 60
outdir = "out/scan_small"             # beside the job; never inside the framework checkout

[buffers.src]                         # one table per buffer argument, by name
size = 805306368                      # zero-filled where no fill reaches
fill = [{file = "img/rows_a.bin"}, {file = "img/rows_b.bin", at = 402653184}]
read = {file = "rows_b_back.bin", at = 402653184, length = 65536}

[buffers.dst]
size = 1048576
read = "sorted.bin"

[buffers.cfg]
file = "img/cfg.bin"                  # size defaults to the file's

[buffers.hist_lo]
size = 4096
[buffers.hist_hi]
size = 4096
[buffers.trace]
size = 65536

[scalars]
n_rows = 4096                         # packed by the argument's declared type and size
mask = 0x80000001                     # an unsigned int argument

[expect]                              # each output whole: another length is a failure
"sorted.bin" = {equals = "ref/sorted.bin"}
"rows_b_back.bin" = {equals = "img/rows_b.bin", at = 0}
# or {sha256 = "<64 hex digits>"} (no at, not with equals)

[record]
to = "/path/to/records.jsonl"         # or a study directory; default: the study the job
study = "bringup"                     #   file (else the working directory) is in
workload = "4096 rows, one pass"
```

Before the card: the job is checked against the xclbin (every buffer and scalar argument
given, fills inside their buffers and their files, all buffers of a bank within the bank's
size, scalars that fit their type, no two arguments the job sets with overlapping register
declarations, `timeout_s` a number of seconds above 0, an `[expect]` form whose every key
applies, `[record] link = "function"` only with an `[expect]`). An argument linked to a
**group of banks** (`sp=GridScan.src:HBM[0:3]`: the xclbin lists four memories for it) is
checked against the group's size, the four banks summed (before 2026-11-24 against its
first bank only, so a buffer larger than one 256 MiB bank was refused on a group that
holds it); buffers on groups that share a bank are checked together, and the plan names
the memory as v++ spells it (`HBM[0:3]`, `HBM[0:7]`). **Two arguments
may name one buffer** (a kernel that reads and writes one memory through two ports):

```toml
[buffers.rd]
size = 8388608
[buffers.wr]
same_as = "rd"        # the same buffer object, set on this argument too
```

The shared buffer is allocated once, in the first argument's memory, counted once
against it, and set on both arguments (`arg` lines of the helper's plan); the other
argument must reach every bank of that memory, and its table holds `same_as` only. `--dry-run` stops there and prints the plan. Then, **under the card
lock** (taken by the command itself, as runtime sessions do: do not wrap it in `flock` of
the same file: a lock a parent holds is refused at once; `ASP_CARD_LOCK_HELD=1` when a
parent holds the workspace lock, which is then not taken while `--lock F` still is; `--lock
F` takes the workspace lock first and then F when the host has one), the card is read and the
run is refused unless the interface UUID matches; then the inputs are digested (what is
about to be sent), the helper loads the xclbin, allocates each buffer in its argument's
bank, fills, moves everything to the card, runs the kernel once, moves back the buffers
that are read, and writes the files, each closed and checked (a failed write or close, or
a file of another size, fails the run). The inputs are digested again: a file rewritten
while the helper read it fails the run. The lock is released after the card's loaded xclbin
is read. A helper that exits non-zero fails the run, whatever its RESULT line said. Each
`[expect]` output is compared whole: one of another size than the plan read is not equal
(`why: short: N of M bytes`, or `long`), whatever its bytes or digest. A reference longer
than `at` plus the output is compared by its prefix, and the check says so
(`reference_bytes`, `why: prefix: N of M reference bytes`). A buffer the job sizes below
4096 bytes is allocated 4096 (XRT's smallest) and read back at the size the job gave.
Each check also says whether the output is byte for byte what was filled into its own
range (`same_as_input`): such an output is equal to its reference whether or not the
kernel ran.

**Before anything is written to the card** the helper reads the kernel's state. In args
mode, and in raw mode when the job declares the HLS control word (`[raw]
standard_control = true`: start, done and idle in the word at 0x0), it reads that word
before any buffer is filled and refuses the run unless idle (bit 2) is set: a kernel still
running from an earlier run (one whose poll limit ended first) would read the buffers
being filled and end this run's poll with its own done. The result and the record say
`idle_before_start = yes`, or `unknown` for a raw job that declares no control word (then
only the done check below guards it). XRT refuses a register access on a kernel opened over
several compute units: for such a kernel the helper opens `name:{instance}` when the job
names the instance (`kernel = "name:{instance}"`), and reads no idle word when it names
none (`unknown`; the job runs as before). When the idle read and the done read are the same
word (0x0), the done word before the start is the one the idle read saw (a clear-on-read
done is gone after it).

**The helper** is `agentsparse/foreign/xrun.cpp`, about 370 lines on the XRT native C++
API, compiled once with the system `g++` into `~/.cache/agentsparse/xrun/<digest>/`
(digest of the source and the XRT install). Not pyxrt: on this XRT it exists for the
system Python 3.6 only and corrupts unsigned scalars; the ctypes bindings have no usable
call for a kernel's arguments.

**Outputs** (in `outdir`): the files read back, `plan.tsv` (what the helper was told),
`xrun.log`, and `run.json` (xclbin identity, the compatibility verdict, the phase times,
each check, the sha256 of every filled byte range, the record id).

**The record** (one per run, through `results.append`): tier `fpga`, harness `foreign`;
link `function` when the job checks outputs, else `behaviour`. The counts:
`outputs_checked` (outputs compared), `outputs_equal` (equal to their reference),
`outputs_changed` (equal and not what was filled into them: the only comparisons that
show the kernel wrote anything), and `bit_exact` (every output equal). A run whose every
output is equal and none changed is `behaviour`, with a note: each comparison would have
passed had the kernel never run; `ok` false when the kernel did not complete or an
output differs. Metrics: the phase times in microseconds (`xclbin_load_us`, `alloc_us`,
`fill_us`, `h2d_us`, `kernel_us`, `d2h_us`, `write_us`, `total_us`; `kernel_us` is the start
to done of one `xrt::run`, a host-timed span, not a throughput claim) and
`bytes_to_device`, `bytes_from_device`. `tools` say what ran with the identity every
card-run record carries, made by the same helper as the engine-run records
(`results.card_identity`; contract bridge.md, "What ran on the card"): `backend = card`,
`bitstream`, `xclbin_sha256`, `xclbin_uuid`, `xclbin_interface_uuids`, `xclbin_platform`,
`interface_uuid` (the one the card check matched), `card_shell`, `device`, `xrt`,
`clk_mhz`, `requested_mhz`, `bitstream_build` / `bitstream_linked` when the xclbin has a
build directory beside it, and `identity_verified` (with `identity_unverified`, why not:
an unreadable xclbin, or a run that started before `link_finished.txt`); then the run's
own `kernel`, `job`, `job_sha256`, `inputs_sha256`, `runner`, `card_lock` (`taken: the
workspace card lock`; with `--lock <file>`, `taken: the workspace card lock and <file>`, or
`taken: <file>` on a host without a workspace lock or with it held by the caller (the
record then adds `the workspace card lock not taken: ASP_CARD_LOCK_HELD=1`); or `not taken:
ASP_CARD_LOCK_HELD=1 (a parent holds it)`), and the marker `foreign_run = 1`. `run.json` also carries the
xclbin's warnings (`xclbin_warnings`, printed by `--dry-run` too). `params` are the scalar arguments and `clk_mhz`.

**Where the record goes.** `[record] to` (a records file or a study directory) when the
job names one. Else, when the job file is inside a study (or, failing that, the working
directory is), **that study's records**, with the study's `study` and `visibility`; the
outputs then default to `results/foreign/<job stem>/` in the study (run outputs, not
sources: later records do not turn dirty). A `[record] study` or `visibility` that
contradicts the study is refused before the card is touched. The record's `unit` is the
kernel (or `[record] unit`), never the study's top: the dossier lists these records in a
table of their own ("Card runs of other designs", with what ran), keeps them out of every
other table, answer and check, says in the brief how many there are, and never reports
them stale. Outside a study the record's `study` defaults to `foreign` and `visibility` to
`private`, in `<outdir>/records.jsonl`.

## Closed kernels

Some kernels are not described by their metadata: a closed accelerator whose only
documentation is its own host program. The one this was built on (the released U280
bitstream of FlightLLM: S. Zeng et al., "FlightLLM: Efficient Large Language Model
Inference with a Complete Mapping Flow on FPGAs", FPGA 2024; artifact
doi:10.5281/zenodo.10422477, MIT licence) declares its control registers as scalar arguments, a scalar over the high
word of an instruction pointer, a cycle counter as a scalar, and 24 data masters at
offset 0, each connected to all 32 HBM banks; its host allocates one 256 MiB buffer per
bank, lays the weights and inputs at offsets in each, passes the three instruction
buffers' addresses by register writes, and starts and polls the control register itself.
A job can say all of that; each addition is used only when the job says so (the format is
in the docstring of `agentsparse/foreign/job.py`):

- **Buffers by bank**: `[memory."HBM[15]"]` (or `[memory.NAME]` with `bank = "bank1"`,
  `DDR[1]` also accepted) with the same `size`, `file`, `fill` and `read` keys as
  `[buffers.*]`, allocated on that bank by memory index rather than through an argument.
  With `addressing = "absolute"` (the kernel reaches its banks as bank base + offset) each
  such buffer must sit at its bank's base: the helper allocates these first and compares
  the address XRT gives with the base the xclbin declares; when they differ the run is
  refused before the kernel starts. One absolute buffer per bank. A buffer that is neither
  absolute (`absolute = false`) nor named by a raw register write is refused: nothing
  would tell the kernel where it is. In raw mode the same holds for `[buffers.*]`: each
  must be named by a raw register write (`same_as`, which sets an argument, is refused),
  and a buffer whose memory reaches above 4 GiB needs its `high` word written as well as
  its `low`.
- **Arguments left unset**: `[unset] buffers = [...]` for buffer arguments with no address
  register (offset 0) and `scalars = [...]` for scalars that are really control or status
  registers, with `why = "..."`. A buffer argument with an address register cannot be left
  unset. The other arguments still go through `set_arg` and `xrt::run`.
- **Raw-register mode**: `[raw]` sets no argument and runs no `xrt::run`. The helper writes
  the job's `writes` in order (a word, or `low` / `high` = the low or high word of a named
  buffer's device address), writes `start` (default `0x0 <- 1`), polls `done` (default
  until bit 1 of `0x0` is set) for at most `timeout_s`, writes `after` (acknowledgements),
  and reads each register of `read` into the result; the poll reads done once more after
  its time limit. **Before the buffers are filled** it reads the done register once: done
  bits an earlier run left set (a run that timed out, on a kernel that holds done until
  acknowledged) would end the poll at once and pass the old registers off as this run's.
  A second read clears them on a clear-on-read kernel (`ap_ctrl_hs`); else the job's
  `after` writes are made (its own acknowledgement, `ap_continue` on `ap_ctrl_chain`) and
  the word read again. Bits still set (a done some hand-written RTL holds until the next
  start) do not refuse the run: the start is written, and a done is then accepted only once
  the done bits have been seen low after the start; never low within `timeout_s` fails the
  run (the done seen may be an earlier run's, or this run finished before the first poll
  could see done low: a kernel of a few microseconds). The result and the record say what
  happened (`done_before_start`, `stale_done_cleared_by` = `read`, `after`, `start` or `none`),
  and the record counts the polls (`done_polls`). A `writes` entry at the start offset is
  refused (`start` writes it), as is a `timeout_s` below 1 ms (the helper waits in whole
  milliseconds); an address given only in `after` does not tell the kernel where a buffer
  is. **Guard**: `[raw]` names the kernel
  and the sha256 of the xclbin its register list was written for; a job for another kernel
  or another xclbin is refused before the card. `[scalars]` and `[unset]` are refused in
  raw mode. A poll that times out leaves the kernel running: the result says so.

`--dry-run` prints the placement and the whole register protocol. In the record a raw run
says `mode = raw`, each register read of a run that ran is a metric (`metric` and `unit`
as the job names them, else `reg_<name>` in `word`; a name the runner records itself,
`kernel_us`, `bit_exact`, `outputs_equal`, `done_polls` and the like, is refused), `placed_buffers` lists the buffers on banks (`absolute`
when the address was checked), `unset_args` what the job left unset; `kernel_us` in raw
mode is the host-timed span from the start write to the poll that saw done. `run.json`
gives every buffer's device address.

## A run made by another host: `asp xclbin record --host-log`

When a design has run through its own host program, one log of that run becomes one record
beside the `asp xclbin run` records of the same bitstream:

```sh
asp xclbin record --host-log run/host.log --xclbin stc.xclbin --host-binary bin/host \
  --metric kernel_us us 'run time: (\d+) ns' --scale kernel_us 1e-3 \
  --metric cycles count '^\s*\d+\s+\d+\s+(\d+)\s*$' \
  --pass 'COMPARE WITH .*TEST OK' --fail 'COMPARE WITH .*TEST (?!OK)' \
  --to path/to/study --variant case_128 --workload "..."
```

`--metric NAME UNIT REGEX` takes the first match (multi-line) and its first group; a
pattern that matches nothing refuses the import. `--pass` / `--fail` count log lines:
`outputs_checked`, `outputs_equal`, `bit_exact`, `link = function` (else `behaviour`);
`ok` is false when a fail line was found (with `--pass` or without it) or `--pass` was
given and no pass line was found. The record is `tier = fpga`, `harness = foreign`,
`unit` the kernel; `tools` carry the xclbin's card identity (read now from the file
named), `identity_source = host log`, `card_xclbin_check = not made: ...` (nothing read
the card while that program ran), `host_binary`, `host_sha256`, `host_log`,
`host_log_sha256`, `host_log_names_xclbin`, `host_command` (`--command`) and the marker
`foreign_host_run = 1`. What ran rests on the log: `host_log_names_xclbin` is `uuid` (the
log names the xclbin's UUID); `yes` (every `.xclbin` path the log names exists here,
relative ones from the log's directory, with the sha256 of the `--xclbin` file); `name
only` (the log names that file name by a path that does not exist here, so the bytes
cannot be compared); `other: <path> differs` or `other: <path>` (another file or name);
or `no`. Only `uuid` and `yes` leave the identity verified; the others make it UNVERIFIED
(the file on the command line is the caller's word, not what the log says ran), and the
dossier and `asp next` then leave the record out of their evidence. `--dry-run` prints it without appending.

## What it does not do

- Multi-kernel sequences: one job is one kernel run. A design that runs prefill then
  decode is two jobs with a host step between them.
- Host-side preparation of a foreign design's buffer images: that is the design's own
  host logic; the job takes the files it writes.
- A per-kernel resource split, or any resource number for an xclbin that does not carry
  one: then only the link's own reports know.
- Streaming or free-running kernels (`ap_ctrl_none`), several compute units at once,
  repeated runs with timing statistics (a job runs once; repeats are several jobs).
- Working out a closed kernel's protocol: the job states it; where it came from (the host
  program's source or, for a closed one, reading its binary) is the job writer's work.
- Raw mode cannot abort a kernel that never signals done, and allocation by bank cannot
  choose an address inside a bank: an absolute buffer is checked to be at the base, no
  more.
