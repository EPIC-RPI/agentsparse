# Interface contract: sat-add

Written by the agent, approved by the researcher before any hardware (contract `brief.md`
in the agentsparse package). Status: **draft**

## 1. Restatement
Add two signed `DATA_W`-bit numbers; with `SATURATE = 1` a sum outside the signed range
is clamped to its nearest end, with `SATURATE = 0` it wraps (two's complement). Worked
example at `DATA_W = 8` (range -128..127):

| a | b | a + b (9 bits) | SATURATE = 1 | SATURATE = 0 |
|---|---|---|---|---|
| 100 | 27 | 127 | 127 | 127 |
| 100 | 28 | 128 | 127 | -128 |
| -100 | -29 | -129 | -128 | 127 |
| -128 | -128 | -256 | -128 | 0 |
| 5 | -7 | -2 | -2 | -2 |

## 2. Interface
- `clk`, `rst_n`: synchronous active-low reset.
- `in`: `in_valid`, `in_ready`, `in_a [DATA_W]`, `in_b [DATA_W]`, ready/valid; one pair
  per transfer.
- `out`: `out_valid`, `out_ready`, `out_data [DATA_W]`, ready/valid; one sum per transfer,
  in input order. After reset `out_valid = 0`, `out_data = 0`.
- Harness: none (function and cost only; the brief asks no behaviour question). The
  landing spot is unknown, so nothing is claimed about one.

## 3. Data formats
Signed two's complement, `DATA_W` bits, one element per port; no packing.

## 4. Parameters
`DATA_W = 8` (element width), `SATURATE = 1` (1 clamps, 0 wraps; the baseline is
`SATURATE = 0`), `SUM_W = DATA_W + 1` (derived: the exact sum), `TB_N = 256` (stream
length a testbench drives). Base point: the defaults. No sweep is asked for.

## 5. Assumptions invented
- One registered stage, one element per cycle, is enough (*provisional*: the brief states
  no rate).
- `DATA_W = 8` covers the brief ("int8") (*provisional* for other widths).

## 6. Correctness definition
Bit-exact against `model/sat_add.py::sat_add` on every transferred element: the exact
sum in `SUM_W` bits, then clamped (`SATURATE = 1`) or truncated to `DATA_W` bits
(`SATURATE = 0`). No ties exist. Output order equals input order; no element is dropped
or duplicated under any pattern of gaps and stalls.

## 7. Module plan
- `sat_add`: one registered ready/valid stage computing the clamped sum; golden
  `model/sat_add.py::sat_add`.

## 8. Evidence plan
- Q1: cost at `synth_fpga`, metrics `lut`, `ff`, `wns_ns`; baseline: the same unit
  wrapping (`[baseline]` in study.toml), recorded beside it; expected: a few LUTs more than the baseline
  (two comparisons and a multiplexer on 8 bits), WNS positive at 300 MHz.
- Q2: function at `sim_rtl`, metrics `bit_exact`, `cycles_per_elem`; expected: bit-exact,
  1.0 cycles per element without stalls.
