# Where each tool runs

Every program the package starts (an EDA or vendor tool, git, make, a child Python) is
started by one function in [`agentsparse/hwtools/launch.py`](../agentsparse/hwtools/launch.py).
To find where Vivado runs, grep for `launch.vivado(`; for yosys, `launch.yosys(`; and so on.
A test (`tests/test_launch.py`) fails when code outside `agentsparse/hwtools/` starts a
program any other way; its short allow-list names the files still left (below).

## What every launch gets

- **Its own process group under a time limit** (`hwtools/proc.py`): the command runs under
  GNU `timeout -k`, in its own session, and the whole group is killed at the limit, when
  the waiting call raises, when the command returns, and when the parent exits. A
  simulation's `Vtop` or a yosys child never outlives the command. So a script run this
  way (`asp slots run -- script.sh`) that starts a job in the background (`&`, `nohup`) and
  returns ends that job too; a job meant to outlive it starts its own session
  (`setsid`). A launch with no natural bound (a bitstream link, a
  sweep point, a model evaluation) gets `launch.LONG_TIMEOUT_S` (two days).
- **The site environment** (`site.json` `path_prepend` and `env`, `hwtools/site.py`), unless
  the caller passes its own `env` (git and the injector's CLI keep the caller's).
- **The binary from the site config**, then the site `PATH` (`launch.find`).
- **One result**, `launch.Run`: `returncode`, `stdout`, `stderr`, `seconds`, `log`, and the
  three ways a launch does not finish, none of which raises: `missing` (the tool is not on
  this host), `timed_out`, `error` (it could not be started). `run.ok` is exit 0,
  `run.why()` one line saying why not, `run.tail(n)` the last lines of the output.
- **A tool that is missing is a gap, not a failure**: commands report it as `SKIPPED` and
  exit 3, or 1 with `--strict` (`agentsparse/exits.py`, `launch.gap_code`). `asp check`
  probes every binary once and marks one that is on disk but fails its version call
  `BROKEN`; lint treats a broken Verilator as absent instead of charging its error to the
  study's files.
- **A log**, with `log=`: the command line, the working directory, the whole output and how
  it ended. Vendor tools write their own logs as well (`vivado -log`, `yosys -l`).

## The tools

| Tool | Function | Started by | Logs |
|---|---|---|---|
| Vivado (batch) | `launch.vivado(tcl, tclargs, log=...)`, under `vendor_slot("vivado")` | `hwtools.vivado.ooc` (`asp synth`, `asp regress`, `asp sweep`; the replay cost step), `verify.netlist.vivado_netlist` (`asp gls`), `harness.memory_path.fpga.build.package_xo` (every harness kernel; the operator's through it) and `harness.memory_path.fpga.cost.run_vivado`, `harness.stream.fpga.cost.slot_report` (`asp deploy`) | `build/<point>/synth/vivado/vivado.log`; `build/<point>/gls/vivado/vivado.log`; `<build>/package_kernel.log`; `<build>/cost/kernel_util.log`, `slot_util.log` |
| v++ (link) | `launch.detach("v++", link.sh)` (detached, under the time limit, holding a vendor slot) or `launch.program(link.sh)`; `launch.vpp` for a direct call | `harness.memory_path.fpga.build.start_link` (`asp deploy build`) | `<build>/link.log`, `link_logs/`, `link_exit.txt` |
| Vitis HLS | `launch.vitis_hls(["-f", tcl])`; the co-simulation `launch.watch(...)` under its watchdog (`flow.cosim_watch`) | `flow.hls.vitis` (hls flavor: csim and csynth in a fresh project; job `vitis_hls <steps>`: a `light` slot, `hwtools.slots.job_pool`), `flow.hls.cosim` (the cosim step: the same project reopened, job `vitis_hls cosim`, a vendor slot) | `build/<point>/hls/vitis_hls_stdout.txt`, `vitis_hls_cosim_stdout.txt` |
| xsim (`xvlog`, `xelab`, `xsim`) | `launch.xsim(stage, args)` (found beside Vivado) | `verify.replay.run_xsim` (`asp gls --synth vivado`) | `build/<point>/gls/replay_vivado/replay.log` |
| yosys (site, with slang) | `launch.yosys(args)` | `hwtools.synth` (`yosys_stats`, `yosys_xilinx`, `slang_elaborate`), `verify.netlist`, `verify.equiv`, `verify.mutate` (equivalent mutants), `verify.prove` (slang probe), `lint.cone` (S6, S14, S15), `hwdoc.elab`, `browser.logic`, `browser.fsm` (`asp doc`), `asic.explain`, `asic.memory`, `asic.gatesim`, `harness.cells.emu` | `build/<point>/gls/yosys/yosys.log`; `<mutant>/equiv.log`; otherwise the tail in the result |
| yosys (ASIC) | `launch.yosys(args, asic=True)` (`tools.yosys_asic`, else `yosys`) | `hwtools.synth.asap7_sta` (replay cost step) | `<workdir>/synth.log` |
| Verilator | `launch.verilator(args)`; the model it builds with `launch.program` | `lint.tools.verilator` (S11), `export.rtl` (the closure Verilator reads, the self-contained check), `export.cmodel` (the C++ model and its example, `launch.program`), `harness.operator.fastsim` (the fast simulator: its model, then `launch.program` per run), `lint.vtree.run` (the style rules S1, S3-S7, S9, S10 and S13: one `--json-only --dump-tree-json` run per file), `verify.equiv` (port signedness of a design read through slang), `verify.replay.run_verilator` (`asp gls`), `verify.equiv.simulate` (`asp equiv`), `asic.gatesim` (gate-level activity), `harness.cells.emu` | `<work>/replay.log`; otherwise the tail in the result |
| cocotb simulation (make -> Verilator -> `Vtop`) | `launch.watch("make", ...)` (heartbeat, streamed) or `launch.make(args)` | `flow.rtl.run_cocotb` (`asp regress` sim_rtl, `asp gls`, `asp mutate`, `asp doc --waves`), `harness.lib.cocotb_run.run` (every harness testbench and harness simulation), `asic.activity.cocotb_dump`, `hwtools.sim.run_testbench` | `build/<point>/sim/<module>/sim.log`; `<build>/sim_build_<top>_<hash>/run.log` |
| ORFS (make) | `launch.make(args, stdout=log, stderr=launch.STDOUT)` | `asic.orfs.run` (`asp asic`) | `<workdir>/make.log`, ORFS's `logs/` and `reports/` |
| OpenROAD | `launch.openroad(["-no_init", "-exit", tcl])` | `asic.run.analyze` (sign-off STA, power) | `<flow workdir>/signoff_<corner>_<tag>.log` |
| OpenSTA | `launch.sta(["-exit", tcl])` | `hwtools.synth.asap7_sta` | `<workdir>/sta.log` |
| SymbiYosys | `launch.sby(args, python_exe=...)` (on the interpreter beside `sby`) | `verify.prove` (`asp prove`, regress step `prove`) | `<work>/proof_<task>/logfile.txt` |
| git | `launch.git(args, cwd=...)`; `launch.git_batch` for `cat-file --batch` | `results.records` (source and dirty state), `dossier.staleness`, `dossier.report`, `guide.state`, `browser.build`, `flow.new`, `harness.replay.starter`, `harness.lib.vendor`, `asic.platform.versions` | none |
| child Python | `launch.python(args, exe=...)` | `flow.regress` (golden pytest, lint, the injector re-run), `flow.params.config_view`, `flow.hls.gen_vectors`, `flow.sweep` (one regress per point), `bridge.agreement` (a study's agreement script), `asic.memory` (FakeRAM2.0), `harness.memory_path.slices.run` (simulation shards) | `build/<point>/lint.log`; `build/<point>/golden.xml` |
| card host commands | `launch.shell(script)` (XRT settings sourced, then the host program) | `harness.memory_path.slices.run` (card slices), `harness.cli` (`asp deploy run` points of the memory-path harness), `harness.stream.cli` (`asp deploy run` on a stream study) | the result rows |
| the injector's CLI (`tmi`) | `launch.run("tmi", ...)` | `harness.replay.accuracy` (`asp replay eval`), `harness.cells.emu` (`tmi emu check`) | the output directory of the run |
| other site tools | `launch.tool(name, args)`: `g++`, `dot`, `netlistsvg`, `verible_format`, `verilator_coverage`, `xclbinutil` | `flow.hls.portable`, `browser.layout` and `browser.build` (Graphviz), `hwdoc.export` (schematics), `lint.tools` (S11 format), `verify.coverage`, `harness.memory_path.fpga.build`, `harness.operator.host.memory` (`xclbinutil`) | `build/.../hls/tb_portable.txt`; otherwise the tail in the result |
| XRT tools for any xclbin | `launch.tool("xclbinutil", ...)`, `launch.tool("xbutil", ["examine", ...])`, `launch.tool("g++", ...)` (the helper, once), `launch.program(asp_xrun, [plan])` | `hwtools.xclbin` (`asp xclbin info`, `check`), `foreign.runner` (`asp xclbin run`, its raw-register mode too) | `<outdir>/xrun.log`; `~/.cache/agentsparse/xrun/<digest>/build.log` |
| version probes | `hwtools._probe.probe(name, args)` (from a scratch directory), `launch.version` | `asp check`, every wrapper's `check()` | none |

`asp synth` reaches Vivado in a line you can follow: `flow.cli.cmd_synth` ->
`flow.regress.Run.run` -> `Run.step_function("synth_fpga")` (one table of steps) ->
`Run.step_synth_fpga` -> `flow.rtl.vivado_run` -> `hwtools.vivado.ooc` -> `launch.vivado`.

## How a design is read into yosys

Every place that reads a design into yosys builds its read commands with
`hwtools.synth.yosys_reads(sources, top, include_dirs, defines=..., defer=...)`: one
`read_verilog -sv` per file, or, when a vendored library cell is among the sources, one
`read_slang` with the cells' include directories (yosys' own parser rejects the PULP cells).
`hwtools.synth.reader_yosys` picks a yosys that has `read_slang` for such a design (the
ASIC yosys may not); the ASIC flows elaborate a vendored design to plain Verilog first
(`asic.design.elaborate_vendored`). The design's sources come with the library modules they
use from `harness.lib.with_library`.

## Left outside the launch layer

Nothing: the last five files (the memory-path card host commands
in `harness/cli.py`, the operator kernel's Vivado packaging, the fast simulator's
Verilator build and runs, `xclbinutil --dump-section` in `harness/operator/host/memory.py`
and a study's agreement script in `bridge/agreement.py`) start their programs through
`launch` (`launch.shell`, `launch.vivado` through the memory-path build's `package_xo`,
`launch.verilator` / `launch.program`, `launch.tool`, `launch.python`), and
`tests/test_launch.py`'s `ALLOWED` is empty. Every harness kernel is packaged by one script,
`harness/memory_path/fpga/package_kernel.tcl`, with its AXI4 masters as an argument. The
IP is staged first (`build.stage_ip`: sources flat in `ip/src/`, every header the sources
include at the path the `` `include `` names below `ip/include/`), packaged in place, and
the .xo is then elaborated the way the platform linker synthesises it
(`check_kernel_ip.tcl`: the core instantiated from the .xo's IP repository,
`synth_design -rtl -mode out_of_context`, under a minute), so a missing header, macro,
package or module fails at packaging time instead of 13 minutes into the link.
