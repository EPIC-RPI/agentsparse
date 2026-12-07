# Feasibility dossier: approx-mul

- **Unit.** An 8x8 signed approximate multiplier described at the logic level: partial products are generated exactly; the K least-significant columns of the partial-product array are not compressed with adders but reduced with a bitwise OR per column (no carries out of those columns), and a constant correction term may be added. K is the design parameter (0 is the exact multiplier). The researcher has this as a sketch, not a netlist: making it precise is part of the job. … (the rest of the paragraph is in brief.md)
- **Landing spot.** The multipliers of an int8 multiply-accumulate array (the framework's replay core). Harness: `replay`, baseline unit `mul_exact`.
- **Workload.** TinyLlama-1.1B `mlp.down_proj` (int8 activations and weights), wikitext.
- **Baseline.** The exact 8x8 multiplier in the same core.

Contract **approved** by the researcher · commit `72ee277` · 860 records · [full audit](audit.md#verdict) · [guided tour of the design](design.html#tour)

**Health:** 5 failed run(s) (5 cited by the author as negative results) · [record health](audit.md#health)

<a id="tradeoff"></a>
## Trade-off

*Rows: the baseline, then K at the points the contract's evidence plan names, at CORR = 0 (the evidence plan). Each cell is one number, then the candidate against the baseline (× is candidate ÷ baseline, % the change); the tier is under each heading; ↓ or ↑ says which way is better.*

| Design point | Perplexity ↓ · `eval` | LUT ↓ [cell] · `route_fpga` | LUT ↓ [datapath] · `route_fpga` | LUT ↓ [core] · `route_fpga` | FF ↓ [core] · `route_fpga` | WNS (ns) ↑ [cell] · `route_fpga` | WNS (ns) ↑ [datapath] · `route_fpga` | Area (µm²) ↓ [cell] · `route_asic` | Area (µm²) ↓ [datapath] · `route_asic` | Area (µm²) ↓ [core] · `synth_asic` |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: mul_exact | 14.83 | 64 | 1,223 | 1,410 | 611 | +1.393 | +0.608 | 48.14 | 891.7 | 9,588~ |
| K = 2 | 14.85 (+0.15 %)≠ | 98 (×1.53) | *not measured* | 2,147 (×1.52) | 739 (×1.21) | +0.724 | *not measured* | *not measured* | *not measured* | 9,512 (×0.992)~ |
| K = 4 | 14.87 (+0.26 %)≠ | 97 (×1.52) | *not measured* | 2,164 (×1.53) | 739 (×1.21) | +0.569 | *not measured* | 49.85 (×1.04) | *not measured* | 9,465 (×0.987)~ |
| K = 6 | 14.99 (+1.1 %)≠ | 94 (×1.47) | 1,684 (×1.38) | 1,973 (×1.40) | 739 (×1.21) | +0.788 | +0.494 | 43.23 (×0.898) | 781.4 (×0.876) | 9,382 (×0.979)~ |
| K = 8 | 15.26 (+2.9 %)≠ | 93 (×1.45) | 1,556 (×1.27) | 1,885 (×1.34) | 739 (×1.21) | +0.723 | +0.533 | 38.07 (×0.791) | 738.5 (×0.828) | 9,265 (×0.966)~ |

*Same at every point: FF 32 [cell] (`route_fpga`), 590 [datapath] (`route_fpga`); BRAM 0 [cell, datapath] (`route_fpga`), 0.5 [core] (`route_fpga`); DSP 0 [cell, datapath, core] (`route_fpga`); Cycles / elem 0.06259 [core] (`sim_rtl`).*

*Perplexity: LAYERS = all (also recorded: LAYERS = 10).*

*LUT [cell], LUT [core], FF [core], WNS (ns) [cell], Area (µm²) [core]: C = 0 (also recorded: C = 178, C = 3, C = 33).*

*Ratios over a baseline recorded differently (≠): K = 2, Perplexity: products twin or_kc:mul_or_sm_kc against injector exact path (cell proven exact on every input pair (65536)); K = 4, Perplexity: products twin or_kc:mul_or_sm_kc against injector exact path (cell proven exact on every input pair (65536)); K = 6, Perplexity: products twin or_kc:mul_or_sm_kc against injector exact path (cell proven exact on every input pair (65536)); K = 8, Perplexity: products twin or_kc:mul_or_sm_kc against injector exact path (cell proven exact on every input pair (65536)).*

*Synthesis cells, ports: untimed (LUT [cell], LUT [datapath], LUT [core], FF [core], WNS (ns) [cell], WNS (ns) [datapath]).*

*One row is not one measurement: its columns were measured at different points (ACT_AW = 6 in LUT [core], FF [core]; 4 in Area (µm²) [core]; RES_AW = 8 in LUT [core], FF [core]; 4 in Area (µm²) [core]; WT_AW = 12 in LUT [core], FF [core]; 6 in Area (µm²) [core]).*

*Marks: ~ estimated: modelled or a stand-in, not measured; ≠ its ratio divides by a baseline recorded differently (tool or framework version, workload or parameters; listed below the table).*

Not in this table: other designs `mul_or_bw_*` (9), `mul_trunc6`; columns Mean rel. error (%) [cell, workload], Mean error distance (lsb) [cell, workload], Error rate (%) [cell, workload], fmax (MHz) [cell, datapath], Cycles [core], WNS (ns) [core], Dyn. power (mW) [cell, datapath, core] ([audit](audit.md#verdict)).

<details><summary>Records behind each cell (value ÷ its baseline)</summary>

- Perplexity ↓ (`eval`): baseline mul_exact `3b4c90`; K=2 `716752` ÷ `3b4c90`; K=4 `69c9bf` ÷ `a5b5df`; K=6 `403382` ÷ `abf1a4`; K=8 `76f07a` ÷ `ba07cf`
- LUT ↓ [cell] (`route_fpga`): baseline mul_exact `c1451a`; K=2 `14cc4e` ÷ `c1451a`; K=4 `819de7` ÷ `16076b`; K=6 `9477a6` ÷ `58a65f`; K=8 `e4b997` ÷ `63e0ee`
- LUT ↓ [datapath] (`route_fpga`): baseline mul_exact `ed93be`; K=6 `f29980` ÷ `154e1a`; K=8 `154f3a` ÷ `ed93be`
- LUT ↓ [core] (`route_fpga`): baseline mul_exact `fd32b1`; K=2 `132f7c` ÷ `fd32b1`; K=4 `5ce7b5` ÷ `6f441f`; K=6 `e799bd` ÷ `dc89d6`; K=8 `b21e21` ÷ `651427`
- FF ↓ [core] (`route_fpga`): baseline mul_exact `fd32b1`; K=2 `132f7c` ÷ `fd32b1`; K=4 `5ce7b5` ÷ `6f441f`; K=6 `e799bd` ÷ `dc89d6`; K=8 `b21e21` ÷ `651427`
- WNS (ns) ↑ [cell] (`route_fpga`): baseline mul_exact `63e0ee`; K=2 `14cc4e` ÷ `63e0ee`; K=4 `819de7` ÷ `63e0ee`; K=6 `9477a6` ÷ `63e0ee`; K=8 `e4b997` ÷ `63e0ee`
- WNS (ns) ↑ [datapath] (`route_fpga`): baseline mul_exact `ed93be`; K=6 `f29980` ÷ `ed93be`; K=8 `154f3a` ÷ `ed93be`
- Area (µm²) ↓ [cell] (`route_asic`): baseline mul_exact `cfcdab`; K=4 `0c18e4` ÷ `29ec2b`; K=6 `861339` ÷ `0266ae`; K=8 `41cc52` ÷ `cfcdab`
- Area (µm²) ↓ [datapath] (`route_asic`): baseline mul_exact `5c6b47`; K=6 `deb0c2` ÷ `ff3a88`; K=8 `a1c3b4` ÷ `5c6b47`
- Area (µm²) ↓ [core] (`synth_asic`): baseline mul_exact `d99611`; K=2 `2327df` ÷ `cde686`; K=4 `273d17` ÷ `0e724f`; K=6 `7ed83e` ÷ `45dc84`; K=8 `cdabf6` ÷ `d99611`

</details>

![Perplexity against area ÷ baseline over K](dossier-tradeoff.svg)

*Perplexity against area ÷ baseline over K; the baseline is the square. From the table above: `cfcdab` `3b4c90` `0c18e4` `69c9bf` `861339` `403382` `41cc52` `76f07a`.*

<a id="questions"></a>
## Questions

|  | Question | Status | From the records | Author's statement |
|---|---|---|---|---|
| Q1 | Exhaustive error metrics for K = 2, 4, 6, 8, with and without the correction term. | answered at `model` (estimated) as planned | cell: Error rate K = 2: 6.25, K = 4: 31.6, K = 6: 59.9, K = 8: 76 % against 0 % for the baseline; Mean error distance K = 2: 0.125, K = 4: 3.344, K = 6: 32.84, K = 8: 176.2 lsb against 0 lsb for the baseline (`model`, the table's points) [→](audit.md#q1) | On uniform operands (all 65,536 pairs) the two sign forms have the same error magnitude without correction: mean error distance 0.125 at K = 2 (`768c51` sign-magnitude, `7eef64` … |
| Q2 | Area and timing of the cell and of a 16-lane core, at 300 MHz on the FPGA and in ASAP7, against exact. | answered at `route_asic` as planned | cell: Area 38.07–49.85 µm² over 3 points against 48.14 µm² for the baseline (×0.791 to ×1.04) (`route_asic`, the table's points) [→](audit.md#q2) | On the FPGA no working variant is smaller than exact. |
| Q3 | Perplexity when the cell replaces exact multiplication, for the K values worth considering, at least on a subset of layers. Where is the knee? | answered at `eval` as planned | Perplexity K = 2: 14.85, K = 4: 14.87, K = 6: 14.99, K = 8: 15.26 against 14.83 for the baseline (+0.15 % to +2.9 %) (`eval`, LAYERS = all) [→](audit.md#q3) | Only the sign-magnitude form is usable, and its loss grows steeply from K = 4 on: on all 22 `down_proj` layers the perplexity is 14.8534 at K = 2 (`716752`), 14.8694 at K = 4 … |
| Q4 | Is there a K where the area saving is worth the accuracy cost? A direct answer. | answered at `eval` as planned | Perplexity K = 2: 14.85, K = 4: 14.87, K = 6: 14.99, K = 8: 15.26 against 14.83 for the baseline (+0.15 % to +2.9 %) (`eval`, LAYERS = all) [→](audit.md#q4) | No K is worth using in this landing spot. |

<a id="not-shown"></a>
## What was not shown

- No records at all for: behaviour, projection.
- Estimated, not measured: Area (µm²) ↓ [core].
- 5 contract assumption(s) still marked provisional ([audit](audit.md#assumptions)).

<!-- dossier inputs (sha256): results/records.jsonl=11d0b9c215e75c25e0d9db96c2d8b4afa52c3a72982e0ecfbc022f77271a0d64 verdict.md=04c50d81a50190fc13edf1b493570f19afea4fed0cdf33a398e1d13f0cd16d5c brief.md=2f8da6553780b513b681e1efea20c280f22337f609f58a4c66560a08854a8695 contract.md=6ab0e3f312e860e69eb4ba2a56326cc413692f6578283e5ab38c87884accfe7b decisions.md=70796e79d7e92bf5c711b565c130dfb75d4225acd21d4e048ff88a8493da051d study.toml=c5a23c675f67b71c5ae419162e637c2d9a38d6ebe0e0d0ab4f1de6beebb13f35 -->
