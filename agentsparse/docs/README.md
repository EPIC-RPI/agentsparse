# Documentation

In reading order. The repository's [README](../README.md) says what AgentSparse is, who it
is for, how it was made and what it needs.

## The first hour

1. [`INSTALL.md`](INSTALL.md): the two conda environments, and what each optional tool adds.
2. [`site-setup.md`](site-setup.md): the site file that names your tools; `asp check`.
3. [`tutorial/`](tutorial/README.md): a saturating adder from `asp new` to a dossier,
   replayable without a vendor tool (`tutorial/run.sh`).
4. [`getting-started.md`](getting-started.md): a study with your own agent, the tiers, what
   runs where and how long, the glossary.
5. [`examples/`](examples/README.md): the stall bench, the HLS schedule lint and a
   floorplan solve, each in seconds.

## Status

- [`ROADMAP.md`](ROADMAP.md): what exists, the known weak spots, what comes next, and the
  experimental, frozen parts with their known defects.
- [`archived.md`](archived.md): core, experimental and archived features in one table.
- [`../CHANGELOG.md`](../CHANGELOG.md): changes since the first public release.

## Using it

- [`commands.md`](commands.md): every command, by study phase.
- [`harnesses.md`](harnesses.md): choosing a harness; the HLS stall check.
- [`testbench.md`](testbench.md): cocotb recipes.
- [`verification.md`](verification.md): gate-level simulation, mutation, equivalence,
  proofs, co-simulation, negative controls.
- [`asic.md`](asic.md): the ASAP7 flow.
- [`fit.md`](fit.md), [`floorplan.md`](floorplan.md), [`memplan.md`](memplan.md): before
  and during a link on the card.
- [`foreign-xclbin.md`](foreign-xclbin.md), [`export.md`](export.md): other people's
  bitstreams, and our units in other flows.
- [`bridge.md`](bridge.md), [`system-check.md`](system-check.md),
  [`operator-frames.md`](operator-frames.md), [`emulation.md`](emulation.md): from the
  model to the unit and back.
- [`dossier.md`](dossier.md), [`reading-a-dossier.md`](reading-a-dossier.md),
  [`hwdoc.md`](hwdoc.md): the report and the design browser.
- [`project.md`](project.md), [`landing-spots/`](landing-spots/README.md): projections to
  landing spots (optional, mostly provisional).
- [`host-overhead.md`](host-overhead.md), [`library.md`](library.md): host dispatch
  measurements, the RTL library.

## Reference

- [`contracts/`](contracts/README.md): the binding interfaces the tools check.
- [`architecture.md`](architecture.md): the package map.
- [`design/`](design/): design notes of the operator slot, the HLS stall check, the
  foreign-memory adapter and the block-sparse attention specification.
- [`tools.md`](tools.md), [`tool-results.md`](tool-results.md): where tools are launched,
  and what the wrappers return.
- [`testing.md`](testing.md): test tiers, slots and the merge gate; see also
  [`../CONTRIBUTING.md`](../CONTRIBUTING.md).

## Background and lessons

- [`notes/`](notes/README.md): curated background pages and lessons from building the
  framework and the designs it was used on.
