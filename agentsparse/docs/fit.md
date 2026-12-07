# Will it fit and route? (`asp fit`, `asp fit link`, calibration)

Out-of-context synthesis says what a unit costs and how fast it is alone. It does not say
whether the unit, linked into a platform's shell, will route and at what clock: on the U280
operator shell, units that met 300 MHz out of context have linked at 143 MHz or not routed
at all. `asp fit` places and routes the kernel a link would build in the region the
platform leaves it, before a link of several hours; `asp fit link` reads a link's own
checkpoint the same way. This note says what each runs and reports, how far the fit's
prediction is from the links it is calibrated against (section 4, a table of data), and
which early warnings `asp synth` and `asp lint` print.

## 1. Where the platform puts a kernel

The kernel's three AXI masters go to HBM, at the bottom of SLR0. The platform's dynamic
region there is `pblock_dynamic_SLR0` (clock regions X0..X6 Y0, X0..X5 Y1..Y2, X0..X3 Y3
and X5Y3, with slice, RAM and DSP ranges beside them): 41,700 slices, 333,600 LUT. The
platform's own logic (HBM interconnect, `ulp_ucs`, parts of the static region that overlap
the pblock) holds 2,771 of those slices and 2 RAMB36 sites (`--write-region` rule: a slice
where it holds 2 or more LUTs or 4 or more FFs), so a kernel is left about **311,000 LUT**
(`agentsparse/flow/data/fit_u280_region.json`). The kernel clock (`clk_kernel_00`) has a
setup uncertainty of 0.058 ns. Platform `xilinx_u280_gen3x16_xdma_1_202211_1`, Vivado
2023.2.2, the link's implementation defaults (no directive on `place_design` or
`route_design`).

## 2. `asp fit`

```
asp fit                       # in a study whose harness is the operator shell
asp fit --kernel <asp deploy build dir>   # a packaged kernel: exactly what a link took
asp fit --unit U --soft-reset --sequencer # the kernel those deploy build options make
```

`asp fit` takes `asp deploy build`'s kernel options (`--unit`, `--soft-reset`,
`--sequencer`, `--engines`, `--dispatch`, `--engine-pcs`, `--bind`, `--no-dense-small`,
`--strategy`, `--slr`, `--profile`, `--ila`, `--phys-opt`) and fits the kernel they make;
the record names them (`tools.fit_options`, beside `tools.fit_units`). Link-time options
(`--bind`, `--strategy`, `--slr`, `--ila`, `--phys-opt`) are named but do not change what
is placed. With `--kernel` the options are refused: a packaged kernel is fitted as it was
built (its own options are read from its `build.json`), and the record carries the study
parameters it was packaged at (`build.json` `study_params`, written by `asp deploy build
--set NAME=VALUE`), not the study's base values. A study parameter point is packaged with
`asp deploy build --set NAME=VALUE --package-only` and fitted with `--kernel`.

**What runs** (`agentsparse/flow/fit.py`, `hwtools/tcl/fit_ooc.tcl`, one Vivado job in a
host slot):

1. **The kernel, not the unit alone.** In a study: the operator kernel `asp deploy build`
   would package (the generated `op_krnl` top, the shell, the built-in units and the
   study's, `harness/operator/cli.prepare_kernel`), staged as the packaged IP stages it
   (`memory_path/fpga/build.stage_ip`). With `--kernel`: the sources of an existing
   package (`kernel_pkg/ip/src`, in the packaging's order).
2. **Out-of-context synthesis** at the kernel clock with the platform kernel clock's setup
   uncertainty (0.058 ns, from a link's routed timing summary). The kernel's AXI ports are
   left unconstrained: the platform's side of them is registered.
3. **Confined to the platform's region**: pblock `pb_fit` = the ranges of
   `pblock_dynamic_SLR0`, the whole kernel in it, `CONTAIN_ROUTING` (a reconfigurable
   partition's routing stays inside it), and `PROHIBIT` on the RAM sites the platform's
   own logic held there in the measured link (`flow/data/fit_u280_region.json`, written by
   `asp fit link --write-region`). The slices are *not* prohibited: scattered
   single-slice prohibits break the carry chains' columns ("Shape Builder 18-150: Failed to
   create CARRY shape ... has a PROHIBIT constraint", then Place 30-99). The kernel is
   therefore offered about 7 % more slices than a link leaves it.
4. **Placed and routed with the link's defaults** (`opt_design`, `place_design`,
   `phys_opt_design`, `route_design`, no directives), stopped at the budget
   (`--budget-min`, default 60). A congested route takes hours; placement of a kernel above
   100k LUT on a loaded host has taken more than 40 minutes on its own, so a budget that
   ends before placement does gives no verdict (below).
5. **The same physical reports as `asp fit link`**, on the run's own design.

**What it reports**: the stage reached (what the last marker of `fit_ooc.tcl` says was
finished: synthesis, placement, routing, the physical reports) and, when the budget stopped
it, the Vivado command it was in; synthesized LUT/FF/LUTRAM/BRAM/DSP; the router's initial
congestion per direction (level and share of tiles); overlaps after the first pass;
unroutable signals; region use (section 3); worst paths by module (`asp synth explain`'s
grouping of the 200 worst); the widest nets; the placement warnings of section 5; a
verdict, one of `fits`, `routes below the target clock` (with `, congested` at router level
5 or more), `routes, congested`, `at the edge` (routing ran and did not finish within the
budget), `does not route`, `no verdict` (the budget stopped the run before placement
ended: routing never started, nothing is called), `no result` (Vivado stopped before
placement ended for another reason), with the clock a routed WNS allows
(`1000 / (period - WNS)`, how v++ scales a missed kernel clock); and the **link class** the
calibration supports (section 4): what the calibration's cases say about a fit like
this one, counted, with the number of links it rests on.

JSON in `build/fit/fit.json`; in a study a `route_fpga` cost record with `params.fit` (the
region: a fit point is not an out-of-context point) and metrics `routed`, `fit_clock_mhz`,
`router_congestion_level`, `router_congested_tiles_pct`, `route_overlaps_first`,
`unroutable_nets`, `region_lut_density`, `link_clock_mhz` (class `meets` only), `wns_ns`,
`place_wns_ns`, `lut`, `ff`, `dsp`, `bram_tiles`, `lut_as_memory`; `tools.fit_class` the
class (`none` without a verdict). `ok` is "routed, setup timing met". A run the budget
stopped before placement ended writes its record too (`ok` false, `fit_class` `none`, the
synthesis counts and the stage in the note), exits 3 (no answer, no failure), so the
attempt leaves a trace. `lut` ... `lut_as_memory` are the **whole kernel's** (shell, every
unit of it): `tools.fit_scope = "kernel"` and `tools.fit_units` say so, and the unit's own
share, where the hierarchical utilization has its instances, is `unit_lut`, `unit_ff`,
`unit_dsp`, `unit_bram_tiles`, `unit_lut_as_memory` with `unit_instances` (summed over an
engine array). The dossier's default trade-off table never takes a unit's cost from a fit
record; a fit record needs no baseline (`asp next`).

**What it leaves out**: the platform's own logic is absent (its RAM sites prohibited, its
slices not), so its routing demand (the HBM interconnect's buses, the static region's
locked routes through the dynamic region) is missing and the placer is not pulled towards
it; the kernel's ports are not placed at the HBM interface; the other dynamic SLRs are not
offered (every link read kept the kernel in SLR0). Links have packed the kernel tighter
than the fit did (section 4).

**In context: tried, not available.** Placing and routing the new kernel *inside* a link's
checkpoint, the platform's logic locked, fails at the first step: emptying the kernel cell
(`update_design -cells ... -black_box`) is refused ("Coretcl 2-1501: ... not marked as
reconfigurable module, and the design has routing information"), also after its nets were
unrouted and its cells unplaced. Two ways remain, neither built: unroute the static region
too (the whole device is routed again), or a nested reconfigurable partition for the kernel
(a platform change).

## 3. `asp fit link` and the region-use figures

```
asp fit link <link .dcp>      # the physical picture of a link (no record)
```

`asp fit link <checkpoint>` opens the checkpoint in a host slot and writes, for the kernel
instance: its cells and everyone else's per clock region, by class and by occupied position
(LUT positions, slices, RAM and DSP sites); the pblocks; `report_design_analysis
-congestion` (placer final and router initial windows, the cells in them); route status and
the nets left unrouted, grouped by module; the 40 widest nets with the clock regions they
span; the cells in the router's congestion windows; the **failing setup endpoints by
instance** (the 20,000 worst failing paths, one per endpoint: per instance below the kernel
the endpoints, worst slack, SLR crossings, net share of the delay and logic levels, as a
tree `--depth` levels deep). The link's own `runme.log` gives the placer's and router's
congestion tables, overlaps after the first routing pass and unroutable signals.

**A checkpoint away from its log.** The `runme.log` read is the one beside the checkpoint
(`impl_1`). A checkpoint a link hook wrote elsewhere (`link/ckpt/routed.dcp`), or one copied
out, has none: whether it is routed then comes from the checkpoint's own route status
(routable against fully routed nets), the command says the placer's and router's summaries
are unavailable and why, and `--log <impl_1/runme.log>` reads them from where the log is,
with the link's routed timing summary and clock uncertainty beside it when the checkpoint's
own directory has none.
Before 2026-11-25 such a reading printed `routed: None ... placed WNS None ns`.

**Which kernel.** The kernel cell is found from the link's metadata: the compute-unit
instance names of `_x/link/int/xclbin_orig.xml` (or a `*.xclbin.info` beside its output,
or `--xclbin FILE`), each looked up as `level0_i/ulp/<instance>/inst`, else
`level0_i/ulp/<instance>`. With no metadata the guess takes a direct child of
`level0_i/ulp` named `*_1` that is no platform block; when nothing matches, the command
stops and lists the candidates. `--scope INSTANCE` names it.

**Routed WNS.** The routed WNS printed is the link's own routed timing summary beside the
checkpoint (`*timing_summary_routed.rpt`, the report `asp deploy status` reads). The
router's last `Estimated Timing Summary` in `runme.log` (Route 35-57) is the router's
estimate before signoff timing and differs by some picoseconds (-3.669 against -3.657 ns
in one link); it is printed beside it when it differs. The placed WNS is the placer's
estimate.

**The region-use figures.** Both commands read the clock regions holding at least 1 % of
the kernel's LUTs and print:

- **the kernel's LUT over the LUT positions of those regions**: `asp fit`'s region use, the
  scale of the calibration's region-use column (section 4); in a fit there is no platform
  logic, so this is the fit's `region_lut_density`;
- **all logic there** (the kernel's and everyone else's) over the LUT positions, slices and
  FF of those regions, and the kernel's LUT over the positions everyone else leaves: a
  link's packing, *not* on `asp fit`'s scale (in one link the kernel took 42.0 % on the
  fit's scale, all logic 46.8 % of the positions, the kernel 44.1 % of what the others
  left; its fit had read 37.1 %).

The scope of both readings is the whole kernel (shell and every unit), never the study's
unit alone.

## 4. Calibration: a list of cases

Each row is one `asp fit` run of an operator-harness kernel at 300 MHz on the U280 and,
unless marked fit-only, the link of the same sources (`fit_from`: `kernel`, `asp fit
--kernel` on the link's packaged IP; `sources`, `asp fit` in the study at the commit the
link was built from), one run each (`flow/fit.py`, `CALIBRATION`; rows are identified by
number in the order they were measured). Fit columns: routed and placed WNS at 300 MHz
(placed: `place_timing_summary.rpt` after `phys_opt_design`), region use (section 3), the
router's initial congestion (worst level / % of tiles; `-`: no table printed, Route 35-449
comes from level 4 up), overlaps after the first routing pass. Link columns: the kernel
clock achieved, the routed WNS **of the kernel clock** (`clk_kernel_00` in the intra-clock
table of the link's routed timing summary; the design's WNS, which a platform clock can
set, is another number), the router's initial congestion.

| row | kernel LUT | fit WNS | fit placed WNS | fit region use | fit router | fit overlaps | link clock | link kernel-clock WNS | link router | class |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 13,392 | +0.327 | +0.558 | 19.9 % | - | 4,761 | 300 MHz | +0.199 | 4 / 0.18 | `meets` |
| L6 | 11,163 | +0.234 | +0.501 | 18.8 % | - | 4,549 | 300 MHz | +0.048 | - | `meets` |
| L4 | 77,512 | +0.007 | +0.210 | 39.2 % | - | 26,595 | 300 MHz | +0.046 | 5 / 0.78 | `thin` |
| L5 | 71,346 | +0.027 | +0.165 | 38.0 % | 5 / 0.53 | 29,558 | 300 MHz | +0.044 | 5 / 0.94 | `thin` |
| L7 | 80,195 | +0.019 | +0.186 | 36.4 % | 5 / 0.39 | 29,107 | 300 MHz | +0.038 | 5 / 0.86 | `thin` |
| L9 | 71,547 | +0.022 | +0.065 | 37.1 % | - | 26,420 | 260.4 MHz | -0.507 | 5 / 0.85 | `thin` |
| L8 | 127,124 | +0.004 | +0.190 | 48.1 % | - | 69,147 | 229.7 MHz | -1.020 | 5 / 2.99 | `uncalibrated` |
| L2 | 110,738 | -0.676 | -0.611 | 48.4 % | 4 / 0.85 | 39,155 | 143 MHz | -3.657 | 6 / 2.91 | `misses` |
| L3 | 115,028 | -0.570 | -0.540 | 45.7 % | 4 / 0.86 | 36,528 | no route | - | 6 / 2.62 | `misses` |
| L10 (fit only) | 71,547 | +0.024 | +0.026 | 40.0 % | 5 / 0.53 | 36,131 | - | - | - | `uncalibrated` |
| L11 (fit only) | 80,191 | -0.013 | +0.172 | 41.4 % | 5 / 0.50 | 30,234 | - | - | - | `misses` |

L8 was fitted from an earlier package of the same unit (the unit's files identical, five
shell files older). L10 is L9's design after a refactor (the same synthesized counts in
every class), L11 is L7's design with 4 LUT and 1 FF fewer: neither was linked. The fits'
reports, cut to what the readers use, are the test data of
`tests/test_fit.py::test_the_stored_fits_read_back_into_their_rows`
(`tests/data/fit/calib/L1` ... `L11`: `run_log.txt`, the two timing summaries' design
summary, `phys/phys_regions.tsv`; `fitparse.run_log` reads the cut exactly as the whole
log).

**What the rows can and cannot carry.** One fit and one link per row: the rows are cases,
counted, not samples of a boundary. A fit is deterministic for identical sources (reruns
gave every number equal), but the near-twins move across every line the table could draw:
four LUT fewer (L11 against L7) moved the routed slack from +0.019 to -0.013 ns and region
use from 36.4 to 41.4 %; a refactor with equal counts (L10 against L9) moved region use from
37.1 to 40.0 % and printed a router table where there was none. And a router stops when
timing is met: every fit of a large kernel that met ended at +0.004 to +0.027 ns, so that
slack says the router got there, not how far it had to go; the closed links ended at +0.04
to +0.05 ns on the kernel clock whatever their fit read. So no class below states a margin
that is enough, and no fit slack is set against a link slack.

**What each class says** (`link_class` in the verdict; the text is built from the table,
counts by size and region use, the clock from the request):

- **`meets`** (met with at least +0.2 ns, `MEETS_MARGIN_NS`, which only the two small
  kernels did): "Two kernels of 11k and 13k LUT at 19 to 20 % region use met in the fit and
  linked at 300 MHz; that is the whole basis." The link clock is given only for a kernel no
  larger and no more crowded than they were; a larger one is told it is larger and gets no
  link clock. The +0.2 ns is where the two small kernels sit, not a margin that is enough:
  in this table it coincides with size, region use, overlaps and placed WNS at once.
- **`thin`** (met with less, inside the region use and router level counted): "The fit met
  300 MHz; of the four calibration kernels of 71k to 80k LUT that also met at 36 to 39 %
  region use, three linked at 300 MHz and one at 260 MHz, and no fit quantity reliably told
  them apart. Treat the link clock as not predicted; both calibration fits that missed (L2,
  L3) were followed by worse links; no calibration fit failed to route or ran out of
  budget." The placed WNS of the fit did put L9
  lowest (+0.065 ns against +0.165 to +0.210 for the three that closed), but it is no rule:
  four points, L10 (L9's twin) read +0.026, and L8 read +0.190 and missed.
- **`misses`** (the fit routed below the clock, did not route, or did not finish routing in
  its budget): both calibration fits that missed the clock (L2, L3) were followed by worse
  links, 143 MHz and no route against the fit's 249.4 and 256.2 MHz; the fit's clock is an
  upper bound. No calibration fit failed to route or ran out of its budget, so for such a
  fit the note says the calibration says nothing of the link.
- **`uncalibrated`** (met beyond the range counted: region use above 40 %, the largest
  counted being 39.2 %; router level above 5): one kernel that met was counted there (L8,
  48.1 %, linked at 229.7 MHz), and the note says so.

The links packed the large kernels tighter than the fit (L9: 42.0 % of the LUT positions
on the fit's scale against 37.1 % in the fit) with about twice the first-pass overlaps; the
fit offers about 7 % more slices than a link leaves and has none of the platform's routing
demand (section 2). Out of context the method cannot tell apart two kernels whose links
ended at 143 MHz and with no route (L2, L3). To turn cases into a boundary, each row would
need its fit repeated under a perturbation (a placer seed or directive, three to five runs)
so that it carries a spread. Cases that would add most: a large kernel whose fit meets with
more than +0.2 ns, a fit between 40 and 48 % region use that is linked, and a small kernel
that meets with less than +0.2 ns.

**Adding a row**: `asp fit --kernel <the link's build directory>` before or after the link
(or `asp fit` in the study at the commit the link was built from, and say so), `asp deploy
status` and `asp fit link <routed .dcp>` for the link's side; a row in `CALIBRATION` under
the next number (`fit_from`, the fit's placed WNS from its placed timing summary, the
fit's and the link's level and share of tiles, the link's kernel-clock WNS from the
intra-clock table of its routed timing summary); the fit's reports cut into
`tests/data/fit/calib/<row>/`; its printed claim in `tests/test_fit.py::CLAIMS`. If a row
breaks `test_the_classes_separate_the_rows_they_rest_on`, restate the classes here.

## 5. Early warnings in `asp synth` and `asp lint`

After every out-of-context synthesis `vivado_ooc.tcl` writes `synth_fanout.tsv`
(`hwtools/tcl/asp_nets.tcl`): the 30 widest nets and every distributed-RAM address net of
more than 200 pins, each with its driver and how many LUTRAM cells, clock enables and reset
pins it drives. `asp synth` prints the warnings below in its synthesis step
(`step.data.placement_warnings`); `asp lint` repeats those of the study's last synthesis at
the default point as notes (saying so when the RTL is newer). `asp fit` prints them for the
kernel it synthesized. All are advisory: no step fails on them, and none prescribes a
design change. Each warning states the reading, the threshold and where the threshold comes
from:

| Warning | Threshold | Linked calibration kernels at or above it | Below it |
|---|---|---|---|
| an address of a LUTRAM buffer drives N LUTRAM cells | N >= 512 (`LUTRAM_LOADS`) | seven: three linked at 300 MHz, one at 260, one at 230, one at 143, one did not route | two: both at 300 MHz |
| data or enable nets of fan-out N (resets left out) | N >= 5,000 (`FANOUT`) | seven: the same seven kernels, the same outcomes | two: both at 300 MHz |
| the unit's LUT over the 311,432 LUT the platform region leaves a kernel | >= 25 % (`REGION_SHARE`) | four: one at 300 MHz, one at 230, one at 143, one did not route | five: four at 300 MHz, one at 260 |

The readings are the fits' own synthesis (`synth_lutram_loads`, `synth_fanout` in
`CALIBRATION`); the warning text states these counts, built from the rows, never one case.
A warning says "a structure this large was in kernels whose links were counted", not "this
kernel will fail": kernels above every threshold linked at 300 MHz. `asp fit` is the check.
A LUTRAM buffer's *bits* alone separated nothing. The flip-flop memory rule (lint S9) is
unchanged.

## 6. Where it sits in the flow

- `asp next`: when the card is the next rung of a shell study (operator, memory-path,
  stream) and the unit's latest out-of-context synthesis record has 30,000 LUT or more
  (`fit.FIT_LUT_THRESHOLD`) with no fit record with a verdict at the base point, the step
  before the card gate is "Fit the kernel before the link" (`asp fit`); when the latest fit
  gave no verdict (a budget stop, an untimed clock), it is "Fit the kernel: no fit verdict
  yet", naming that record. A study whose stop tier is below the card gets no such step.
- `asp deploy build` refuses, in such a study, until a fit record with a verdict exists at
  the point being built (`harness/cli.fit_gate`, `fit.status`, `fit.fit_evidence`); `--no-fit-check` links anyway, `--package-only` is never
  refused. The gate checks the study units in the kernel (`--unit`, else the units
  `prepare_kernel` takes): a large study unit the kernel leaves out does not stop it, and a
  fit record counts for a unit only when the fitted kernel held it (`tools.fit_units`; a
  record without it counts for its own `unit`). A record without a verdict (`tools.fit_call`
  `no verdict`, `not timed`, `no result`, or class `none`) counts for nothing. In a
  stream or memory-path study the same refusal stands, and it says `asp fit` cannot build
  that harness's kernel.
- The evidence-ladder skill lists `asp fit` as the rung between `route_fpga` and `fpga`.
- The threshold of 30,000 LUT is not measured: no link fell between the 13k-LUT kernels that
  closed and the 70k-LUT and larger kernels; it is set below the latter.

## 7. The congestion reading of `asp synth --impl`, and `--rev`

`asp synth --impl` (out of context, unconfined) also writes Vivado's own congestion report
after routing (`report_design_analysis -congestion`, `impl_congestion.rpt`) and reads, from
that and from its log, what `asp fit` reads: the placer's worst level, the router's initial
congestion (worst level and share of tiles, Route 35-449), the overlaps after the first
routing pass, and the windows with the cells in them (`flow/fitparse.impl_reading`). They
go into the `route_fpga` record as metrics `placer_congestion_level`,
`router_congestion_level`, `router_congested_tiles_pct`, `route_overlaps_first`, the report
as an artifact, the windows into the note and the console line. When the router prints no
table the note says so and no router level is recorded. It is a reading of the unit alone,
unconfined: no prediction of a link (section 4 is).

`asp synth [--impl] --rev REV` runs the same flow on an older revision (a commit, tag or
branch) from a detached checkout under `build/rev/<sha>/` (`flow/rev.py`): the working
tree is not touched, the records go into the study's own file with `source.commit` the
revision's (clean), a note naming it and artifacts under `build/rev/<sha>/`; the library
cells are the package's current ones. `asp synth explain --rev REV` reads that run's
reports.

`asp synth explain --from-link <link dir or .dcp>` of a link that did not fully route
(nets with routing errors in `report_route_status`, or a router that ended with failures
or node overlaps in `runme.log`) says so first: the slack and path delays it prints are
then Vivado's estimates on detoured or unrouted nets, which show which modules hold the
worst paths, not by how much a routed design would miss; and it gives no achieved clock
(there is no bitstream).
