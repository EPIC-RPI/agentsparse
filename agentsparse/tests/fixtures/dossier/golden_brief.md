# Feasibility dossier: fixture-gather

- **Unit.** A block gather on the read path: for a list of block indices, fetch BLOCK beats per index and forward them in index order. Synthetic study for the dossier tests; every number in its records is made up.
- **Landing spot.** A data-movement engine in front of a compute array, reading from eight HBM channels. Harness: `memory-path`, baseline unit `passthrough`.
- **Workload.** Synthetic index lists; perplexity on a small model for the accuracy link.
- **Baseline.** The memory-path pass-through unit on the same job.

Contract **approved** by the researcher · not a git repository · 51 records · [full audit](audit.md#verdict)

**Health:** 4 card records carry no bitstream identity (made before the identity cutoff), 1 failed run(s) · [record health](audit.md#health)

<a id="tradeoff"></a>
## Trade-off

*Rows: the baseline, then BLOCK at the parameter the records sweep (no evidence plan names points). Each cell is one number, then the candidate against the baseline (× is candidate ÷ baseline, % the change); the tier is under each heading; ↓ or ↑ says which way is better.*

| Design point | Perplexity ↓ · `eval` | LUT ↓ · `route_fpga` | FF ↓ · `route_fpga` | Port efficiency (%) ↑ · `fpga` | Port efficiency (%) ↑ [hbm_u280_banks2] · `sim_rtl` | Cycles / elem ↓ · `sim_rtl` | Bytes read ↓ · `fpga` | Bytes read ↓ [hbm_u280_banks2] · `sim_rtl` | Unit speedup, projected ↑ · `projection` | End-to-end speedup, projected ↑ · `projection` |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: passthrough | 7.72 | *not measured* | *not measured* | 89.1–90 | 94.2–95.2 | *not measured* | 131,072–524,288 | 131,072–524,288 | *not measured* | *not measured* |
| BLOCK = 1 | *not measured* | 430 | 305 | 17.3 (×0.194) | 18.3 (×0.194) | 1 | 131,072 (×1.00) | 131,072 (×1.00) | 0.198×~· | 0.552×~· |
| BLOCK = 4 | 7.91 (+2.5 %) | 540 | 305 | 64.5 (×0.717) | 68.3 (×0.717) | 1.25 | 524,288 (×1.00) | 524,288 (×1.00) | 0.791×~· | 0.95×~· |

*Unit speedup, projected: projection = request_pricing (also recorded: projection = memory_bound_stream); stated inputs "" (also recorded: stated inputs "channel_gbps=19.2, channels=8").*

*End-to-end speedup, projected: projection = end_to_end_share <- request_pricing (also recorded: projection = end_to_end_share <- memory_bound_stream); stated inputs "share=0.2" (also recorded: stated inputs "share=0.2 <- channel_gbps=19.2, channels=8").*

*Synthesis cells, ports: untimed (LUT, FF).*

*Marks: ~ estimated: modelled or a stand-in, not measured; · a projection quoted as one value: the record states no band, so its uncertainty is not quantified.*

*Not in this table: records at another clock than the 300 MHz target (Area, fmax at 1000 MHz); columns Cycles [hbm_u280_banks2], Time (µs), WNS (ns), Dyn. power (mW) ([audit](audit.md#verdict)).*

<details><summary>Records behind each cell (value ÷ its baseline)</summary>

- Perplexity ↓ (`eval`): baseline passthrough `e68e72`; BLOCK=4 `779b10` ÷ `e68e72`
- LUT ↓ (`route_fpga`): BLOCK=1 `336898`; BLOCK=4 `3c1046`
- FF ↓ (`route_fpga`): BLOCK=1 `336898`; BLOCK=4 `3c1046`
- Port efficiency (%) ↑ (`fpga`): baseline passthrough `91921a` ÷ `2b4666`; BLOCK=1 `229eb8` ÷ `91921a`; BLOCK=4 `bc5304` ÷ `2b4666`
- Port efficiency (%) ↑ [hbm_u280_banks2] (`sim_rtl`): baseline passthrough `b3ab56` ÷ `4d5fa2`; BLOCK=1 `44b7f4` ÷ `b3ab56`; BLOCK=4 `de6c40` ÷ `4d5fa2`
- Cycles / elem ↓ (`sim_rtl`): BLOCK=1 `4cda26`; BLOCK=4 `99b44c`
- Bytes read ↓ (`fpga`): baseline passthrough `91921a` ÷ `2b4666`; BLOCK=1 `229eb8` ÷ `91921a`; BLOCK=4 `bc5304` ÷ `2b4666`
- Bytes read ↓ [hbm_u280_banks2] (`sim_rtl`): baseline passthrough `b3ab56` ÷ `4d5fa2`; BLOCK=1 `44b7f4` ÷ `b3ab56`; BLOCK=4 `de6c40` ÷ `4d5fa2`
- Unit speedup, projected ↑ (`projection`): BLOCK=1 `40a6db`; BLOCK=4 `af9a3d`
- End-to-end speedup, projected ↑ (`projection`): BLOCK=1 `33ee14`; BLOCK=4 `a2e176`

</details>

<a id="questions"></a>
## Questions

|  | Question | Status | From the records | Author's statement |
|---|---|---|---|---|
| Q1 | Is the gather unit bit-exact against its golden model at BLOCK = 1 and 4? | answered at `sim_rtl` as planned | bit exact yes at 2 of 2 point(s); Cycles / elem BLOCK = 1: 1, BLOCK = 4: 1.25 (`sim_rtl`) [→](audit.md#q1) |  |
| Q2 | What are its area and timing in ASAP7? | answered at `route_asic` as planned | Area 2,210–2,320 µm² over 2 points against 900 µm² for the baseline (×2.46 to ×2.58); fmax 1,100 MHz over 2 points against 1,250 MHz for the baseline (×0.880) (`route_asic`) [→](audit.md#q2) |  |
| Q3 | Port efficiency against the pass-through baseline as a function of BLOCK. | answered at `fpga` as planned | Port efficiency BLOCK = 1: 17.3, BLOCK = 4: 64.5 % against 89.1–90 % for the baseline (×0.194 to ×0.717); Time BLOCK = 1: 77.5, BLOCK = 4: 84.84 µs against 15.32–60.43 µs for the baseline (×1.40 to ×5.06) (`fpga`) [→](audit.md#q3) |  |
| Q4 | What speedup does that imply at the landing spot? | answered at `projection` (estimated) as planned | Unit speedup, projected 0.194×–0.717× over 2 points (`projection`) [→](audit.md#q4) |  |
| Q5 | Perplexity under the integer arithmetic the unit implements. | answered at `eval` as planned | Perplexity 7.91 against 7.72 for the baseline (+2.5 %) (`eval`) [→](audit.md#q5) |  |
| Q6 | Power after place and route. | partly: only `route_fpga` (plan `route_asic`) | not answered at the planned `route_asic`; only at `route_fpga`, which cannot answer it in its place: Dyn. power 31 mW over 2 points (`route_fpga`) [→](audit.md#q6) |  |
| Q7 | How many testbench mutants are killed? | no evidence yet | no evidence yet [→](audit.md#q7) |  |

<a id="not-shown"></a>
## What was not shown

- Answered only below the planned tier: Q6 (`route_fpga`, plan `route_asic`).
- No evidence yet: Q7.
- Estimated, not measured: Unit speedup, projected ↑, End-to-end speedup, projected ↑.
- 2 contract assumption(s) still marked provisional ([audit](audit.md#assumptions)).
