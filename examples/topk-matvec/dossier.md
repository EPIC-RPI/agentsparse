# Feasibility dossier: topk-matvec

- **Unit.** Per-row top-k activation sparsity on the input of an MLP layer's second linear (`down_proj`): of the N_IN activations entering the layer, only the K largest in magnitude are kept, so the matrix-vector product reads K of the N_IN weight columns. The unit selects the K columns and computes the product for N_OUT outputs with int8 activations and weights. How the selection is done is open to design.
- **Landing spot.** A compute block next to weight memory: the saving is the weight columns never read. Harness: none (the unit's own simulation).
- **Workload.** TinyLlama-1.1B (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`), `mlp.down_proj` in all 22 layers (N_IN 5632, 2048 outputs), wikitext.
- **Baseline.** The same unit with K = N_IN (dense: every column read).

Contract **approved** by the researcher · commit `783ead4` · 209 records · [full audit](audit.md#verdict) · [guided tour of the design](design.html#tour)

**Health:** 13 whose commit cannot be checked, negative control mutant-count8: caught at 1 of 18 point(s) (a check failed there, as declared) · [record health](audit.md#health)

<a id="tradeoff"></a>
## Trade-off

*Rows: the baseline, then K at the points the contract's evidence plan names, at N_IN = 5632 (the evidence plan). Each cell is one number, then the candidate against the baseline (× is candidate ÷ baseline, % the change); the tier is under each heading; ↓ or ↑ says which way is better.*

| Design point | Perplexity ↓ · `eval` | LUT ↓ · `route_fpga` | FF ↓ · `route_fpga` | WNS (ns) ↑ · `route_fpga` | Area (µm²) ↓ · `route_asic` | Dyn. power (mW) ↓ · `route_asic` | Cycles / elem ↓ · `sim_rtl` | Bytes read ↓ · `sim_rtl` | Unit speedup, projected ↑ · `projection` | End-to-end speedup, projected ↑ · `projection` |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: dense | 14.79 | 1,511 | 808 | +0.676 | 1,241 | 1.57 | 1.001 | 90,112 | *not measured* | *not measured* |
| K = 704 | 26.28 (+77.7 %)≠ | 2,249 (×1.49) | 2,504 (×3.10) | +0.430 | 3,004 (×2.42) | 2.82 (×1.80) | 2.013 (×2.01) | 11,264 (×0.125) | 7.12×~· | 1.29×~· |
| K = 1056 | 19.69 (+33.1 %)≠ | 2,264 (×1.50) | 2,520 (×3.12) | +0.482 | *not measured* | *not measured* | 2.014 (×2.01) | 16,896 (×0.188) | 4.93×~· | 1.26×~· |
| K = 1408 | 17.35 (+17.3 %)≠ | 2,263 (×1.50) | 2,520 (×3.12) | +0.419 | 3,020 (×2.43) | *not measured* | 2.015 (×2.01) | 22,528 (×0.250) | 3.77×~· | 1.24×~· |

*Same at every point: BRAM 0 (`route_fpga`); DSP 0 (`route_fpga`).*

*Perplexity: baseline variant = dense (also recorded: baseline variant = identity+fxp-int8row+exact).*

*Area (µm²), Dyn. power (mW): corner = tt (also recorded: corner = ss).*

*Cycles / elem, Bytes read: no named workload (the testbench's vectors) (also recorded: workload `TinyLlama/TinyLlama-1.1B-Chat-v1.0:model.layers.10.mlp.down_proj:50vec`).*

*End-to-end speedup, projected: stated inputs "down_proj share of a decoder layer's weight bytes <- fixed_from=preamble_cycles" (also recorded: stated inputs "down_proj share of the MLP block's weight bytes <- fixed_from=preamble_cycles").*

*Ratios over a baseline recorded differently (≠): K = 704, Perplexity: document_sha256 d538476873d7d2d6bc3ea61b0528ade95f6a4b8bff9bd7692786d842e321b123 against 3ffdc60a403a61b6c2b7c8cff55629091e2b500c2238301f31a2c1a041bb9e36; K = 1056, Perplexity: document_sha256 70f342e5c2c58c5885b58232f6e23830c934aa63f16f72d6b2eef010f447b441 against 3ffdc60a403a61b6c2b7c8cff55629091e2b500c2238301f31a2c1a041bb9e36; K = 1408, Perplexity: document_sha256 221535b20e61e82ec14e02d0255d88b521dbcd0af5518abee29693c1a7941075 against 3ffdc60a403a61b6c2b7c8cff55629091e2b500c2238301f31a2c1a041bb9e36.*

*Synthesis cells, ports: untimed (LUT, FF, WNS (ns)).*

*One row is not one measurement: its columns were measured at different points (ACC_W = 26 / 27 in LUT, FF, WNS (ns), Area (µm²), Cycles / elem, Bytes read; 26 in Dyn. power (mW)).*

*Dyn. power (mW) alone is not energy: energy is power × time, and the time per element or vector is the Cycles / elem column (`sim_rtl`, in cycles: divide by the clock); no record states energy.*

*Marks: ~ estimated: modelled or a stand-in, not measured; ≠ its ratio divides by a baseline recorded differently (tool or framework version, workload or parameters; listed below the table); · a projection quoted as one value: the record states no band, so its uncertainty is not quantified.*

*Not in this table: columns fmax (MHz), fmax (datapath, at its clock) (MHz), Latency (cycles), Cycles ([audit](audit.md#verdict)).*

**Scope & verification:** Dyn. power (mW) activity: gate-level simulation, vectors `tb/topk_matvec`, coverage 1.00.

<details><summary>Records behind each cell (value ÷ its baseline)</summary>

- Perplexity ↓ (`eval`): baseline dense `aa12aa`; K=704 `ba15ae` ÷ `aa12aa`; K=1056 `32b7aa` ÷ `aa12aa`; K=1408 `3cb8a2` ÷ `aa12aa`
- LUT ↓ (`route_fpga`): baseline dense `f7b273`; K=704 `152d77` ÷ `ceb8ef`; K=1056 `6f01d1` ÷ `627ec1`; K=1408 `2ccf0a` ÷ `f7b273`
- FF ↓ (`route_fpga`): baseline dense `f7b273`; K=704 `152d77` ÷ `ceb8ef`; K=1056 `6f01d1` ÷ `627ec1`; K=1408 `2ccf0a` ÷ `f7b273`
- WNS (ns) ↑ (`route_fpga`): baseline dense `f7b273`; K=704 `152d77` ÷ `f7b273`; K=1056 `6f01d1` ÷ `f7b273`; K=1408 `2ccf0a` ÷ `f7b273`
- Area (µm²) ↓ (`route_asic`): baseline dense `bd6f78`; K=704 `dfe953` ÷ `b28a4f`; K=1408 `f8cd1c` ÷ `bd6f78`
- Dyn. power (mW) ↓ (`route_asic`): baseline dense `e95bb1`; K=704 `91d453` ÷ `e95bb1`
- Cycles / elem ↓ (`sim_rtl`): baseline dense `c5938b`; K=704 `b781d4` ÷ `0efb95`; K=1056 `c01482` ÷ `447d83`; K=1408 `212fd6` ÷ `c5938b`
- Bytes read ↓ (`sim_rtl`): baseline dense `c5938b`; K=704 `b781d4` ÷ `0efb95`; K=1056 `c01482` ÷ `447d83`; K=1408 `212fd6` ÷ `c5938b`
- Unit speedup, projected ↑ (`projection`): K=704 `20fb53`; K=1056 `5608ff`; K=1408 `a1b738`
- End-to-end speedup, projected ↑ (`projection`): K=704 `198c70`; K=1056 `7a093c`; K=1408 `ab682f`

</details>

![Perplexity against bytes read ÷ baseline over K](dossier-tradeoff.svg)

*Perplexity against bytes read ÷ baseline over K; the baseline is the square. From the table above: `c5938b` `aa12aa` `b781d4` `ba15ae` `c01482` `32b7aa` `212fd6` `3cb8a2`.*

<a id="questions"></a>
## Questions

|  | Question | Status | From the records | Author's statement |
|---|---|---|---|---|
| Q1 | Accuracy against K, in float and in the int8 arithmetic the unit implements. An earlier float run found perplexity 14.81 baseline, 17.35 at K=1408, 26.03 at K=704 (8 … | answered at `eval` as planned | Perplexity K = 704: 26.28, K = 1056: 19.69, K = 1408: 17.35 against 14.79 for the baseline (+17.3 % to +77.7 %); density K = 704: 0.125, K = 1056: 0.1875, K = 1408: 0.25 (`eval`, the table's points) [→](audit.md#q1) | Accuracy is set by the sparsity, not by the int8 arithmetic. |
| Q2 | Is there a selection architecture that makes K=704 to 1408 practical (a threshold or bucket select, for example), and what does it cost in LUT at 300 MHz and in ASAP7 … | answered at `route_fpga` as planned | LUT K = 704: 2,249, K = 1056: 2,264, K = 1408: 2,263 against 1,511 for the baseline (×1.49 to ×1.50); FF K = 704: 2,504, K = 1056: 2,520, K = 1408: 2,520 against 808 for the baseline (×3.10 to ×3.12) (`route_fpga`) [→](audit.md#q2) | Yes, at a cost flat in K: a magnitude histogram with a threshold scan selects exactly the policy's set, costed here on a 16-output slice of the 2,048-output layer without the 5,632 B activation buffer it reads twice. **(warning: it states 2,264 LUT beside `152d77`, which records 2,249)** |
| Q3 | Cycles per input vector against the dense baseline, and the fraction of weight bytes read. | answered at `sim_rtl` as planned | Latency 11,389–11,392 cycles over 4 points against 5,636 cycles for the baseline (×2.02); Cycles / elem 2.013–2.015 over 4 points against 1.001 for the baseline (×2.01) (`sim_rtl`) [→](audit.md#q3) | About 2x slower than dense per vector, because the unit reads the 5,632 B activation buffer twice (selection pass, then filter pass) and column reads were never the bottleneck in the brief's harness. |
| Q4 | Projection: if weight fetch dominates the layer, what layer-level speedup does the measured column fraction imply, and what does the selector's latency take back? | answered at `projection` (estimated) as planned | End-to-end speedup, projected 1.24×–1.29× over 3 points (`projection`, stated inputs "down_proj share of a decoder layer's weight bytes <- fixed_from=preamble_cycles") [→](audit.md#q4) | If weight fetch dominates, the column fraction gives the unit an 8x / 5.33x / 4x speedup at K = 704 / 1056 / 1408, and the selector's non-overlapped first pass and scan take that back to 7.12x at K = 704 … |

<a id="not-shown"></a>
## What was not shown

- Estimated, not measured: Unit speedup, projected ↑, End-to-end speedup, projected ↑.
- 5 contract assumption(s) still marked provisional ([audit](audit.md#assumptions)).

<!-- dossier inputs (sha256): results/records.jsonl=cca16fde417056d35c968ff22133a4ea0183e7c77d3660111ebe9ede17dbcf00 verdict.md=4fe6285aa7418217f9404904f12211e46ddf54ab79384efc95fcbd5ad02f130a brief.md=bea11c7946e46239f371dc0e1f091819777967a30dc6e09e96e8c92675d107f5 contract.md=d68c8846cab37b5f92ef876cd1e7f0c853c80936eaf6645aaf1377f0a25db778 decisions.md=93415cbeb50b95de331b033aa9762147e366fc9c2b31a57a0b6b46b4d57fc866 study.toml=ea5f2b51ef9a7891b765e8710af8c637c3799384ac00f83a1b5c01b7d05b134b -->
