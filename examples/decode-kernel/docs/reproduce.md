# Reproducing

What can be run again, by what it needs. The tiers go from a laptop with Python to the card.
The scripts were written and run in the studies' own repositories; in this snapshot they
read their tool locations from `link/paths.sh`:

| Variable | Meaning | Default |
|---|---|---|
| `DK_WORK` | one directory for regenerated outputs (TAPA work directory, unit exports, host binary, link directories) | `build/dk-work` inside this directory (ignored by git) |
| `DK_ENV_BIN` | a `bin` directory put first on `PATH`: a Python with the AgentSparse framework importable, `asp`, Verilator, yosys | none |
| `TAPA_HOME` | TAPA's install root (`tapa` and TAPA's `g++` under `usr/bin`) | none (`tapa` on `PATH`) |
| `XILINX_ROOT` | the vendor tools' root (`Vitis/2023.2`, `Vivado/2023.2`, `xrt`) | `/opt/xilinx` |
| `DK_PY` | the Python the scripts run | `python` on that `PATH` |

Set them in the environment, for example
`export DK_WORK=$PWD/build/dk-work DK_ENV_BIN=<env>/bin TAPA_HOME=<tapa>`.

The framework: the records name the AgentSparse package `0.2.0.dev0+03208d61`, a commit of
the project's development repository. The public repository carries the framework under
another commit; the commands used here (`asp export`, `asp floorplan`, `asp xclbin`,
`asp bridge system check`, `asp regress`) exist there, but running this snapshot's scripts
against it has not been checked.

## Tier 1: Python only

Needs Python 3 with NumPy and pytest; the system-check tests also need the AgentSparse
framework.

| What | Command |
|---|---|
| the emulator, packer, graph model and their worked examples | `pytest model/test_dk_*.py` (213 or 214 passed: one test runs only where the optional package `tmi_studies`, the injector's study units, is importable) |
| the sequencer's model | `pytest model/seq` |
| the host's call limits | `pytest tests` |
| every published number, recomputed from the committed card outputs and records | `python evidence/derive.py --check` |

## Tier 2: open hardware tools, no vendor licence

Needs the framework with its open tools (Verilator, cocotb, yosys; SymbiYosys for the
property files), and TAPA 0.1.20250815 for the software simulation. The units' benches run
in their study shape: `python sim/study_view.py <unit> OUT` copies a unit (`attn`, `lin4`,
`elem`, `mem`, `qkv`, or `seq` for the sequencer) back into that shape, and the framework's commands run there
unchanged.

| What | Command |
|---|---|
| a unit's golden tests, lint and RTL simulation (RTL units) or C simulation (HLS units) | `python sim/study_view.py lin4 OUT && cd OUT && asp regress --through sim_rtl --no-record` (HLS units: `--through sim_c`) |
| an RTL unit's design browser (`hw/lin4/design.html`, `hw/attn/design.html`) | `python sim/study_view.py attn OUT && cd OUT && asp doc` (about 20 minutes for `attn` on 16 cores; writes `design.html`) |
| the RTL units exported as TAPA tasks | `sim/export_units.sh OUT 22` |
| the whole task graph in TAPA's software simulation, toy configurations | `DK_ONLY=du sim/tapa/run.sh OUT` (the 24-step calls need `DK_WATCHDOG=3600` on fewer than 16 cores) |
| the floorplan applied from the committed solution, without any vendor tool | `python link/link_ini.py l1b > LINK.ini`; `python link/areas_json.py WORK link/link_1b_n2/areas AREAS --table`; `python link/fp_1b.py WORK AREAS --connectivity LINK.ini --out DIR --cap 0.81 --floorplan link/link_1b_n2/floorplan.json` (the cap is in `settings.env`); `python link/mmap_params.py DIR/apply --buffer 26 --addr 34`; `python link/relay_params.py DIR/apply`; then `cd` to the directory holding `DIR` as `fp` and `sha256sum -c link/link_1b_n2/applied.sha256` (the same steps as the first stage of `link/link_1b.sh`) |
| a link directory against the original's digests, clock, slack and utilisation | `link/relink_compare.py LINK_DIR [--out FILE]` |

`WORK` is a TAPA work directory of the `l1b` graph, which tier 3 compiles; `LINK.ini` is the
connectivity (the HBM binding of the 32 masters) and `AREAS` the per-task area table the
floorplan reads, both written by the two first commands from the committed inputs; the floorplan's
graph check accepts a regenerated one whose only difference is its include paths
(`link/RELINK.md`, "What is asserted about the task graph").

## Tier 3: the vendor tools

Needs AMD Vitis HLS and Vivado 2023.2 (licensed), the platform
`xilinx_u280_gen3x16_xdma_1_202211_1`, and TAPA 0.1.20250815.

| What | Command | Time on the original host |
|---|---|---|
| the `l1b` TAPA work directory (exports, `tapa compile`, pack check) | `link/compile.sh l1b $DK_WORK/hw_l1b $DK_WORK/units_np22` | 8 min at 3 jobs |
| the whole link, stage by stage, detached, with a marker per stage | `link/relink.sh <empty directory>` | about 8 to 8.5 hours on 32 cores |

`link/RELINK.md` is the reference for the link: what it is built from, every stage with its
time and memory (Vivado peaked at 28.3 GB; start with at least 40 GB free), the floorplan,
and what counts as the same result. The link applies the committed floorplan; a fresh
solve gives a different placement problem (`docs/limits.md`). The bitstream will not be
byte-identical to the released one; a repeat is judged by clock, slack and utilisation
bands, then by the card evidence set. One repeat link was made this way
(`docs/evidence.md`, "The repeat link").

## Tier 4: the card

Needs an Alveo U280 with the shell `xilinx_u280_gen3x16_xdma_base_1` and XRT 2.16.204 (the
versions of the original runs), the bitstream (the release asset `dk_top.xclbin`, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`, or one made in tier 3),
and the card images and references of tier 5: the images hold the weights, so the card
cannot be run without them.

| What | Script |
|---|---|
| make a call's job file from its images and scalars | `card/make_job.py`, `card/l1b_call.py` (refuses a dense call past position 65,534) |
| check a job against the bitstream's argument map before it runs | `card/l1b_check_job.py` |
| run it | `asp xclbin run JOB.toml` (the framework) |
| compare the read-backs with the reference, field by field | `card/l1b_read.py` |
| record the result | `card/l1b_import.py` |
| the original sessions' drivers, as run (with the original machine's paths) | `evidence/scripts/n2_run.sh`, `evidence/scripts/short_run.sh` |

## Tier 5: Meta's weights and a GPU

Needs Meta's gated checkpoint `meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8` from
Hugging Face (accept Meta's licence there first; see `docs/licences.md`), and a CUDA GPU
for the reference runs; the original runs each used one H100 (`model/export/export.md`),
and the longest contexts need a GPU of that memory class. Nothing here downloads the
weights for you.

| What | Command |
|---|---|
| the checkpoint through the kernel's packer: logical tensors, rounding report | `python model/export/dk_export.py [--ckpt FILE] [--out DIR]` (defaults under `HF_HUB_CACHE` and `DK_DATA`, `model/export/dk_data.py`) |
| reference run directories from the GPU mirror of the emulator | `python model/export/card_l1b.py runs --out DIR` |
| the card images: 22 weight ports, small buffers, per-call K/V images and scalars | `python model/export/card_l1b.py images --runs DIR --out DIR` |
| Meta's own arithmetic, for the accuracy check | `python model/export/run_eval.py --tokens ... --ckpt ... --params ... --float-model ... --out DIR` (`model/export/meta_ref.py` is the module it imports, not a command) |
| the task scores of the integer model (GPU) | the scripts under `model/export/lc/` |

`model/export/recipe.md` says what Meta's export computes and where the kernel differs;
`model/export/export.md` records the export's own measurements.

## What cannot be reproduced from this snapshot alone

- Nothing in tiers 4 and 5 runs without Meta's weights and, for tier 4, the card.
- The link needs licensed vendor tools and the one platform; the floorplan is calibrated
  for the U280 only.
- The K/V and status read-backs of the card calls (tens of MB a call) are not committed;
  the snapshot keeps the comparisons, status words and run logs per call
  (`evidence/README.md`, "Files").
- The units' full record histories, their mutation runs and their reviews stayed in the
  studies' repositories.

## What was run from this snapshot before it was published

Run on 2026-12-10 from copies of this tree, with the framework at the commit of the public
repository's first release, not the one the records name:

| Command | Result |
|---|---|
| `pytest model/test_dk_*.py` | 213 passed, 2 skipped (214 and 1 where `tmi_studies` is importable) |
| `pytest model/seq`, `pytest tests` | 87 passed; 4 passed |
| `python evidence/derive.py --check` | exit 0: 113 rows (29 sourced, 77 derived, 7 unsourced) |
| `sim/export_units.sh OUT 22` | ran; with `SPLIT=1` the link exports equal the repeat link's apart from comments |
| `DK_ONLY=du sim/tapa/run.sh OUT` | the 3-step toy calls passed; the 24-step call passed with a longer watchdog (766 s on 12 cores); its split variant was not rerun |
| the floorplan applied from the committed solution | both files match `applied.sha256` (on a tier 3 work directory) |
| `lin4`: `asp regress --through sim_rtl` | golden 64 passed, 22 skipped; lint ok; 31 modules simulated |
| `qkv`: `asp regress --through sim_c` | passed with gaps; 18 cases bit-exact |
| `attn` | `asp sim` passed for each of 32 modules; `asp regress` stops at golden (1 of 45 tests pins the digest of a file of the torch-model-injector package that has changed since) |
| `elem`, `seq` | C simulation bit-exact (10 and 35 cases) only with the lint step waived: the current framework's lint reports violations the linked sources already had |
| `mem` | golden tests cannot import from the snapshot alone: they need the history of the kernel-definition study, which is not published |

Known not to work: `sim/tapa/run.sh OUT` without `DK_ONLY=du` (the two older toy stand-in
graphs no longer compile; they did not in the study either). Not run from the snapshot:
tier 3 beyond the link script's copy stage and refused-call step, tiers 4 and 5, SymbiYosys,
and `model/export/check_qk_layout.py` (it needs the weights; its reordering was rewritten
for this snapshot and checked against the previous one on random tensors only).

The units keep older copies of the kernel emulator under `model/<unit>/`; the scrub of this
snapshot changed comments in them, so `sim/study_view.py` writes their present digests into
the view instead of the digests the units pinned. Each run record's `job_sha256` names the
job file as run; `evidence/job_digests.tsv` maps it to the published (path-scrubbed) file.
