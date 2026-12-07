# Third-party RTL in the harness library

The cells below are copied **unmodified** from two open repositories of the PULP platform
(ETH Zurich and University of Bologna) and from one MIT-licensed repository, fable5_llm
(Corey Hahn). They are not our work; they are used because known-good cells, checked by
many designs and tape-outs, are preferred to cells we would write ourselves (fable5_llm's
three arithmetic cells: section "fable5_llm" below). What we wrote around them is ours: the pin and its check
(`../vendor.py`, `pin.json`), the Verilator waiver file (`verilator_waivers.vlt`), the test
fixtures and benches (`../tb/third_party/`) and the data sheets (`../catalogue/`).

## Sources

| Directory | Upstream | Tag | Commit | Licence |
|---|---|---|---|---|
| `common_cells/` | https://github.com/pulp-platform/common_cells | `v1.40.0` | `1281545696eb3fcba50ec5b4275993476a3c710e` | Solderpad Hardware License 0.51 (`common_cells/LICENSE`); one file Apache-2.0 (below) |
| `axi/` | https://github.com/pulp-platform/axi | `v0.39.11` | `42ca270ebd8bbbc1c64ddc0ca712e722eb9e3f06` | Solderpad Hardware License 0.51 (`axi/LICENSE`) |
| `fable5_llm/` | https://github.com/coreyhahn/fable5_llm | none (pinned by bare commit) | `5da450c006b3ad14cf1f1c229309a5128f4cbd12` (2026-10-02) | MIT (`fable5_llm/LICENSE`, "Copyright (c) 2026 Corey Hahn") |

One file carries another licence than its repository, stated in its own header and in
the pin (`file_licenses`): `common_cells/include/common_cells/assertions.svh` is lowRISC's
("Copyright lowRISC contributors", `SPDX-License-Identifier: Apache-2.0`), shipped
unmodified inside `common_cells`. It is under Apache-2.0, not SHL-0.51; the obligations are
the Apache-2.0 ones below (SHL-0.51 is Apache-2.0 with hardware terms), with the notice in
its header kept. Every other vendored HDL file states SHL-0.51 (PULP) or nothing (the
fable5_llm files, under the repository's MIT `LICENSE`); `tests/test_lib_third_party.py`
checks each file's header against the pin.

`axi` v0.39.11 declares `common_cells` 1.39.0 as its dependency (`Bender.yml`, a semantic
version range); the `axi` files here are used with `common_cells` v1.40.0 and pass every
bench in `../tb/third_party/` with it.

## Citation

The `axi` repository asks that work using it cite the paper describing its design and
microarchitecture (`axi/README.md`, vendored here): IEEE Xplore document 9522037
(https://ieeexplore.ieee.org/document/9522037), preprint arXiv:2009.05334
(https://arxiv.org/abs/2009.05334). The entry, with title, authors, journal and DOI as
the arXiv page and the DOI's Crossref record give them (checked 2026-12-02): A. Kurth,
W. Rönninger, T. Benz, M. Cavalcante, F. Schuiki, F. Zaruba and L. Benini, "An
Open-Source Platform for High-Performance Non-Coherent On-Chip Communication", *IEEE
Transactions on Computers*, doi:10.1109/TC.2021.3107726 (published online 2021; take
volume, issue and pages from the IEEE page when printing).

`common_cells` asks for no citation; credit it by name and link wherever a design that
uses it is described.

## Files taken

Only the dependency closure of the adopted cells (see `../catalogue/`), not the whole
repositories, so that every file here has a reason and a test. The exact list with the
SHA-256 of each file is `pin.json`; in short:

- `common_cells/`: `LICENSE`, `README.md`, `include/common_cells/{assertions,registers}.svh`,
  `src/` `addr_decode`, `addr_decode_dync`, `binary_to_gray`, `cdc_fifo_gray`,
  `cf_math_pkg`, `counter`, `delta_counter`, `fall_through_register`, `fifo_v3`,
  `gray_to_binary`, `id_queue`, `lzc`, `onehot_to_bin`, `popcount`, `rr_arb_tree`,
  `spill_register`, `spill_register_flushable`, `stream_arbiter`,
  `stream_arbiter_flushable`, `stream_fifo`, `stream_fork`, `stream_join`,
  `stream_join_dynamic`, `stream_register`, `sync` (`.sv` each).
- `axi/`: `LICENSE`, `README.md`, `include/axi/{assign,typedef}.svh`, `src/` `axi_pkg`,
  `axi_intf`, `axi_atop_filter`, `axi_burst_splitter`, `axi_burst_splitter_gran`,
  `axi_cut`, `axi_demux`, `axi_demux_id_counters`, `axi_demux_simple`,
  `axi_dw_converter`, `axi_dw_downsizer`, `axi_dw_upsizer`, `axi_err_slv`, `axi_fifo`,
  `axi_lite_demux`, `axi_lite_mux`, `axi_lite_regs`, `axi_lite_to_axi`, `axi_lite_xbar`,
  `axi_multicut` (`.sv` each; the four `axi_lite_*` besides `axi_lite_regs` added
  2026-11-24 for the operator kernel's call sequencer).

- `fable5_llm/`: `LICENSE`, `rtl/` `fx_recip`, `fx_rsqrt`, `fx_silu`, `fx_pkg` (`.sv`
  each; `fx_pkg` holds the rounding and clip functions `fx_silu` imports) and
  `rtl/roms/` `recip_rom.hex`, `rsqrt_rom.hex`, `sigmoid_pair_rom.hex` (the seed and
  sigmoid tables the cells read with `$readmemh`).

To add a cell: `python -m agentsparse.harness.lib.vendor add <repo> <path>...` (fetches
the files at the pinned tag or commit and records their hashes), then a fixture, a bench
and a data sheet. A new repository: `... vendor add-repo <repo> --url URL --commit SHA
--license SPDX [--tag T] [--from CLONE] <path>...` (no `--tag` when upstream has no
release: the commit is then the pin, fetched by its hash; `--from` reads a local clone at
that commit, through git, never its working tree). To check: `python -m agentsparse.harness.lib.vendor verify` (offline, files against
the pin) or `... verify --fetch` (re-fetches both tags and checks the commits and every
file). `tests/test_lib_third_party.py` runs the offline check.

## Licence obligations (Solderpad Hardware License 0.51, read in full in `LICENSE`)

The licence is Apache 2.0 with hardware terms (it covers mask works and bitstreams as
"Object" form) and lets the licensee treat the work as Apache-2.0 licensed instead. For
this repository (Apache-2.0) that means:

1. Give every recipient a copy of the licence: `common_cells/LICENSE` and `axi/LICENSE`
   stay beside the files (section 4).
2. Keep the copyright, patent, trademark and attribution notices in each file's header:
   the files are copied byte for byte, and `vendor verify` fails on any change.
3. Mark any modified file prominently as changed. We modify none; a cell that needs a
   change is reported, not patched (a changed cell is no longer the cell others tested).
4. Neither repository has a NOTICE file, so there is no NOTICE text to carry.
5. Distributing a design or a bitstream that contains these cells is distribution in
   "Object" form: the same conditions apply (licence copy, notices). This file and the
   licences travel with the package.
6. No warranty and no liability (sections 7 and 8); the trademarks of the licensors are not
   ours to use beyond describing the origin (section 6).
7. The patent licence ends for anyone who sues over a patent in the work (section 3).

The licence is compatible with this repository's Apache-2.0 licence; our own files keep
Apache-2.0, the vendored files keep SHL-0.51 (and `assertions.svh` its Apache-2.0).

## fable5_llm (MIT)

Source: https://github.com/coreyhahn/fable5_llm, commit
`5da450c006b3ad14cf1f1c229309a5128f4cbd12` (2026-10-02, "add the 3D die flythrough"). The
repository has no release tag, so the pin is the bare commit. The files were taken with
`vendor add-repo fable5_llm ... --from <clone>` from a local clone at that commit, read
through git (`git fetch --depth 1 <clone> <commit>`), and compared byte for byte with the
clone. Nothing of the repository was built or run: its scripts, Makefiles and benches
were not used; the cells run only in our simulator, synthesis and proof flows, on these
files, with our own benches and golden models (`../model/fable5_fx.py`, written from the
cells' arithmetic definition; `../tb/third_party/test_fx_*.py`).

Licence obligations (MIT, read in full in `fable5_llm/LICENSE`): the copyright notice and
the permission notice must be included in all copies or substantial portions. The files
carry no per-file headers, so `fable5_llm/LICENSE` stays beside them and travels with any
package or bitstream holding them; no warranty. MIT is compatible with this repository's
Apache-2.0 licence; our own files around the cells (`asp_fx_stream`, fixtures, benches,
models, data sheets) keep Apache-2.0, the vendored files keep MIT.

Credit: name the repository and its author wherever a design using `fx_recip`, `fx_rsqrt`,
`fx_silu` or `asp_fx_stream` is described.
