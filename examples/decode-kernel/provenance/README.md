# Provenance breakdown of the linked kernel

What share of the 1B kernel's resources and source comes from where: logic HLS generated
from agent-written C++, agent-written RTL, the framework's own cells and inserted control,
TAPA's templates, HLS's operator templates, adopted open cells, and the platform beside the
kernel. A script run, not a record.

## Re-run

    # 1. dump (Vivado, opens the checkpoint read-only; about 20 GB, 5 to 15 minutes)
    source /opt/xilinx/Vivado/2023.2/settings64.sh
    vivado -mode batch -nojournal -source provenance/dump_util.tcl \
      -tclargs <checkpoint.dcp> <DUMP_DIR> [level0_i/ulp/dk_top_1/inst]
    # 2. classify (no Vivado)
    python provenance/breakdown.py <DUMP_DIR> --work <TAPA work dir> --xo <kernel.xo> \
      --out <OUT_PREFIX> --label "post-route"

For the routed design, pass the link's routed checkpoint
(`_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_routed.dcp`) in place of the post-opt
one (`level0_wrapper_opt.dcp`). Never open a checkpoint a running link is writing; the dump
writes nothing back.

## The classes (rules: `classes.toml`)

A cell is counted once, at the deepest instance holding it (the instance's total minus its
children's); the instance's module goes to the first class whose rule matches.

| class | what | recognised by |
|---|---|---|
| A | logic Vitis HLS generated from agent-written C++ tasks, per study (dk-elem, dk-mem, dk-qkv, dk-seq) | the module is a task of the TAPA graph or `<task>_*` |
| F | Vitis HLS operator / control templates inside those tasks | `<task>_mul_*`, `_mac_*`, `_sparsemux_*`, `_flow_control_loop_pipe*`, ... |
| B | agent-written RTL units: the attention unit (dk-attn), the INT4 linear engine (lin4) | their module names (`attn_task*`, `spa_*`, `ak_*`, `lin4_*`, `l4_*`) |
| C1 | control the floorplan inserts (framework RTL written in this project) | `asp_fp_*` |
| C2 | the framework's cell library used inside the RTL units (written in this project) | other `asp_*` |
| D | TAPA's templates: the generated top's FIFOs, relay stations, memory adapters, control | `dk_top`, `fifo*`, `relay_station`, `async_mmap`, `detect_burst`, ... |
| E | adopted open cells, unmodified with their licence headers | pulp-platform common_cells v1.40.0 (`spill_register*`, `stream_fork`, ...) |
| G | the platform (shell, HBM subsystem), outside the kernel cell | design totals minus the kernel cell |

No vendor IP core (floating point, divider) is in the kernel: the float arithmetic is this
project's C++ (own adders and multipliers), so it is in A. HLS's multiplier wrappers infer
DSPs from generated Verilog; they are F by module name.

## The first run

`classes.toml`'s `[pins]` are this run's: the first 1B bitstream's sources, not the linked
tags of the bitstream on the card (the classes and rules apply to both).

`level0_wrapper_opt.dcp` of the first 1B link (post-opt, not routed), 2026-11-28: the kernel cell
442,971 LUT, 405,605 FF, 359 BRAM tiles, 862 DSP; unassigned 0. Output kept in the builder's
scratch (`<data>/card-sessions/prov_run/postopt_breakdown.{md,json}`).

## The bitstream on the card

`link_1b_n2` (sha256 `fe78d8d2...`), routed checkpoint, 2026-12-02: agent-written (A + B + C1 + C2)
78.6 % of the kernel's 415,841 LUT, 85.5 % with F; tables and the run's own limits in
`link_1b_n2/` (README, `routed_breakdown.md`, `routed_breakdown.json`). The 78.7 % quoted
before was the first 1B bitstream's (`2f111f50`, routed: 413,802 LUT).

## Limits

- **Authorship is not in git.** Every commit in these repositories carries the project lead's
  identity only (the project's rule), so git cannot show who wrote a line. The evidence that
  a file is agent-written is: the build-out status log (`a project note (not published)`,
  which task or agent produced each change), the study's design log (entries by task),
  and the agents' working records, none of which is published. "Agent-written" here means:
  produced in this project's agent work by those records; it is not proven per line, and
  nothing more is claimed.
- **The basis of the authorship claim** is the project lead's own statement (2026-11-28): they have
  written no code in this project, only prose in some documents and in the sessions. Every
  line of code in classes A (the C++ behind it), B and C is therefore agent-written by their
  account and by the records above. No repository of the project carries per-commit
  attribution of agent work.
- Class C is "written in this project" by the same evidence; the cells' headers are this
  project's form, and no third-party licence header is in them.
- Resources are post-synthesis or post-opt utilisation (the label says which), not
  placement: a routed checkpoint gives the final numbers, which change by optimisation
  (logic removed or replicated).
- The per-class split follows module boundaries. Logic HLS or Vivado flattened or moved
  across a boundary (cross-boundary optimisation, retiming) counts where it ended up.
- Source lines count files, not live logic: a header line can generate no cell, and the
  generated Verilog's size says nothing about its area.
