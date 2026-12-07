# Interface contract: fixture-gather

Status: **approved** (synthetic). Written for the dossier tests.

## 1. Restatement
Indices [3, 0] with BLOCK = 2 fetch beats 6, 7, 0, 1 in that order.

## 2. Interface
The memory-path request/response interface; one index per cycle in.

## 3. Data formats
256-bit beats, little-endian.

## 4. Parameters
BLOCK (1, 4), N (4096).

## 5. Assumptions invented
- Indices arrive sorted within a job (*provisional*: the index source is not specified).
- A block never crosses a 4 KiB page (*provisional* until the harness measures it).
- Ties do not arise: indices are unique.

## 6. Correctness definition
The output beat stream equals the golden model's, beat for beat.

## 7. Module plan
- `gather_unit`: wiring only.
- `gather_addr`: index to request address; golden `block_address`.
- `gather_count`: counts delivered beats; golden `count_beats`.

## 8. Evidence plan
Q1: function at `sim_rtl` (`bit_exact`, `cycles_per_elem`).
Q2: cost at `route_asic` (`area_um2`, `fmax_mhz`).
Q3: behaviour at `fpga` (`port_efficiency`, `time_us`).
Q4: projection at `projection` (`speedup`).
Q5: accuracy at `eval` (`ppl`).
Q6: cost at `route_asic` (`power_dyn_w`).
Q7: function at `sim_rtl` (`mutants_killed`).
