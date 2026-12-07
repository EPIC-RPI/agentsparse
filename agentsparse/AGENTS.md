# Rules for agents working in this repository

AgentSparse is built for AI agents, and its code was written by them under human direction
(README, "How this was made and how far to trust it"). These rules are load-bearing: they
exist because violating them produces hardware or numbers that cannot be audited. Read the
relevant package `README.md` and contracts before touching code. When a rule blocks you, say
so and stop; do not work around it silently.

A study's goal is a feasibility answer across four questions stored under **five** record
`link` values (`function`, `accuracy`, `cost`, `behaviour`, `projection`), each resting on
recorded evidence, for hardware a researcher can explain (`docs/contracts/README.md`). The
contracts in `docs/contracts/` are binding; a contract change is requested explicitly, never
worked around.

## Hard rules

0. **The contract before the hardware.** A study starts from `brief.md`; the agent writes
   `contract.md` (interface, formats, parameters, invented assumptions, module plan,
   evidence plan) and no hardware is written before the researcher approves it
   (`docs/contracts/brief.md`).
1. **Golden model first.** No RTL or HLS C++ is written or modified before a NumPy golden
   model of the same behaviour exists in `model/` and its tests pass. Each hardware module
   or stage names its golden function in its header; correctness means bit-exact agreement
   with it, shown by that module's testbench (`docs/contracts/hardware-style.md`).
2. **One source of truth for parameters.** Hardware parameters live in the study's
   `model/config.py` (`PARAMS`, plus `derive()` for computed values). Generated headers
   are derived artifacts checked by `asp regress`; never edit one by hand
   (`asp regress --regen` rewrites them). One-run overrides go through `--set` or
   `ASP_PARAMS`, never through an edited constant.
2b. **`asp regress` is the definition of working.** Run it, read its steps, and quote
   numbers from `results/records.jsonl` (`asp results table`), never from a log. Shared
   machinery (drivers, parsers, compatibility headers, Tcl) is called from the package; a
   study never copies it. A fix to shared machinery goes to the package.
3. **Policies are structured objects.** An algorithm proposal is a `Policy` with a
   JSON-serializable config — never a loose kwargs dict, a module-level global, or an
   edited constant. State attaches explicitly at injection time; nothing is stuffed onto
   foreign modules at forward time.
4. **Accuracy numbers travel with efficiency numbers.** Any reported evaluation must include
   the policy's achieved efficiency statistics (e.g. density, bytes or columns read)
   alongside task accuracy. An accuracy claim without its efficiency context is not a result.
5. **Counters and metrics are declared, not invented.** Report only metrics the tools
   actually emitted. If a number was estimated rather than measured (`model`, `est_fpga`,
   `synth_asic`, `projection`, or vectorless power), keep `estimated: true` and name the
   estimator or tier.
6. **Respect tool tiers and human gates.** Prefer the cheapest tier that answers the
   question (`sim_rtl` before `synth_fpga` before `route_fpga` / `route_asic`). Never launch
   bitstream builds (`asp deploy build`), FPGA card runs (`asp deploy run`), or GPU model
   evaluations (`asp replay eval`) without explicit authorization in the brief or task;
   respect host vendor/ASIC job slots (`ASP_SLOT_POLICY=forbid` for software-only test runs;
   `docs/testing.md`).
7. **Terminology discipline.** Simulation (`sim_rtl`, `sim_gate`, `fastsim`) and analytical
   projections (`projection`) are never called hardware or silicon measurements; card runs
   (`fpga`) measure interface behaviour and bit-exactness on the Alveo U280, not single-call
   host wall-clock speed (`docs/host-overhead.md`).
8. **Decisions and negative results are logged, never deleted.** In a study, every design
   decision and negative result goes into `decisions.md`, dated, citing the record IDs that
   support it. In framework work, calibration findings and negative experiments go in the
   harness `CALIBRATION.md` or `docs/`.

## Environment guard

Run `asp check` at the start of a session: it reports the active `site.json`, which flow
steps this host can run, and their tool versions; a missing tool causes dependent steps to
report *skipped*, never *passed*. Never install, upgrade, or patch vendor tools (Vivado,
Vitis, XRT) or modify existing conda environments (`docs/site-setup.md`).
