# Arithmetic cell library

Swappable 8x8 signed arithmetic cells for the replay harness and the injector, to the cell
contract of `docs/contracts/harness.md` (section *replay*). A cell is three files that
must agree, checked by `cells.check` (the drift check):

- `rtl/<name>.sv`: the module, combinational (`a, b -> y`) or pipelined (with
  `localparam int LATENCY`), written to `docs/contracts/hardware-style.md` (lint clean,
  no waivers: `asp lint --files agentsparse/harness/cells/rtl`);
- `rtl/<name>.toml`: the sidecar (operation, class, widths, latency, twin, description,
  `source` and `references` with provenance and licence, `[params]`);
- `model/<name>.py`: the bit-accurate NumPy twin `numerical(a, b, **params)`.

Every twin is proven against its RTL on all 65,536 input pairs in Verilator
(`cells.rtl_check`, testbench `tb/cell/`): `tests/test_cells.py` runs it for `mul_trunc6`,
`mul_exact_p2` and each parameterised cell at a non-default point, and
the catalogue run below checked every catalogue entry (its `sim_rtl` records: 65,536 of
65,536 at each).

## Catalogue

```bash
asp replay cells --markdown                  # the table below (cost from catalogue.jsonl)
asp replay cells --errors                    # error metrics only
asp replay cells --records FILE              # cost from another records file or study
python -m agentsparse.harness.cells --grid mul   # asp replay run arguments
asp replay cells                             # list and drift-check
```

Error metrics are exhaustive over all 65,536 pairs against the exact operation
(`cells.characterize`; MED = mean |error|, MRED = mean relative error over pairs with a
non-zero exact result, WCE = worst-case |error|, bias = mean error, mag bias = mean
(|result| - |exact|), 0-errs = pairs whose exact result is 0 but the cell's is not).
*mag bias* is the one to read for a sign-magnitude or symmetric cell: `mul_bam`,
`mul_mitchell` and `mul_udm` have bias 0 because their errors on positive and negative
products cancel, yet they shrink every magnitude (mag bias = -MED), which is what
accumulates along a dot product; `mul_trunc6` has bias -80.25 (two's-complement
truncation floors) but a magnitude bias of only +1.5. Cost: Vivado 2023.2 out-of-context synthesis on
the U280 part (`xcu280-fsvh2892-2L-e`) at 300 MHz, the cell between an input and an
output register; the flops Vivado keeps are in the FF column (it removes input flops of
operand bits a cell ignores and output flops of constant bits, so FF also shows what the
cell drops); WNS is the register-to-register slack at 300 MHz (3.333 ns); tier `synth_fpga`, read from `catalogue.jsonl` (the records
`asp replay run --scope cell --through synth` wrote; see *Reproducing* below).

| cell | class | op | params | error rate | MED | MRED | WCE | bias | mag bias | 0-errs | LUT | FF | CARRY8 | WNS ns |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add_exact | exact | add | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 25 | 2 | 2.69 |
| add_loa4 | approximate | add | - | 0.6836 | 2.875 | 0.1068 | 8 | 0.25 | 0.125 | 240 | 8 | 25 | 0 | 2.62 |
| add_seg | approximate | add | S=4 | 0.4688 | 7.5 | 0.2911 | 16 | -7.5 | 0.1953 | 240 | 8 | 25 | 0 | 2.63 |
| add_seg | approximate | add | S=2 | 0.7559 | 31.5 | 0.922 | 84 | -31.5 | 2.789 | 252 | 5 | 25 | 0 | 2.95 |
| add_trunc | approximate | add | K=4 | 0.9961 | 15 | 0.6036 | 30 | -15 | 0.6641 | 240 | 4 | 13 | 0 | 2.63 |
| add_trunc | approximate | add | K=2 | 0.9375 | 3 | 0.1206 | 6 | -3 | 0.03906 | 192 | 6 | 19 | 0 | 2.37 |
| add_trunc | approximate | add | K=6 | 0.9998 | 63 | 2.538 | 126 | -63 | 10.66 | 252 | 2 | 7 | 0 | 2.95 |
| mul_bam | approximate | mul | V=6, H=2 | 0.9502 | 145 | 0.108 | 577 | 0 | -145 | 0 | 78 | 26 | 2 | 1.14 |
| mul_bam | approximate | mul | V=6, H=0 | 0.9375 | 80.25 | 0.07587 | 321 | 0 | -80.25 | 0 | 80 | 26 | 4 | 0.844 |
| mul_bam | approximate | mul | V=8, H=2 | 0.9814 | 385.2 | 0.2389 | 1537 | 0 | -385.2 | 0 | 61 | 24 | 0 | 1.63 |
| mul_cmp42 | approximate | mul | K=6 | 0.7041 | 21.47 | 0.06204 | 56 | 0 | 13.56 | 511 | 127 | 32 | 6 | 0.543 |
| mul_cmp42 | approximate | mul | K=4 | 0.3906 | 3.125 | 0.007085 | 8 | 0 | 1.938 | 511 | 135 | 32 | 6 | 0.635 |
| mul_cmp42 | approximate | mul | K=8 | 0.8976 | 148.5 | 0.5222 | 376 | 0 | 124.6 | 511 | 128 | 32 | 4 | 0.098 |
| mul_exact | exact | mul | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 65 | 32 | 8 | 1.8 |
| mul_exact_p2 | exact | mul | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 65 | 64 | 8 | 1.8 |
| mul_mitchell | approximate | mul | - | 0.8789 | 151.3 | 0.03699 | 1024 | 0 | -151.3 | 0 | 114 | 32 | 2 | 0.167 |
| mul_trunc6 | approximate | mul | - | 0.9375 | 80.25 | 0.1596 | 321 | -80.25 | 1.498 | 0 | 44 | 26 | 5 | 1.81 |
| mul_udm | approximate | mul | - | 0.3342 | 55.12 | 0.0147 | 882 | 0 | -55.12 | 0 | 104 | 32 | 4 | 0.784 |

Measured 2026-11-20 (131 records in `catalogue.jsonl`; every cost record reports 0 DSP).
What the table says about the FPGA: Vivado maps the exact 8x8 product to 65 LUTs, and the
sign-magnitude conversion the approximate multipliers need (two negations in, one out)
costs more than most of them save, so only `mul_trunc6` (44 LUT) and `mul_bam` at
V = 8, H = 2 (61) come out smaller than exact; `mul_cmp42` (127 to 135) and
`mul_mitchell` (114) are larger and slower (WNS 0.098 and 0.167 ns at 300 MHz against
1.8 for exact). The approximate adders save only through bits they drop (`add_trunc`,
`add_seg` at S = 2); `add_loa4` and `add_seg` at S = 4 cost what the exact adder costs.
These are FPGA numbers for a cell alone; the ASAP7 tier (`--through asic`) was not run
for the catalogue, so nothing here says how the cells rank in a standard-cell flow.

## Cells and where they come from

| Cell | Design | Provenance and licence |
|---|---|---|
| `mul_exact`, `mul_exact_p2`, `add_exact` | exact baselines (combinational; 2-cycle pipelined form) | written for this library |
| `mul_trunc6` | Baugh-Wooley array, 6 low columns left out | written for this library; Schulte and Swartzlander family |
| `mul_udm` | under-designed 2x2 block multiplier | from the published design (Kulkarni et al. 2011) |
| `add_loa4` | lower-part-OR adder, L = 4 | from the published design (Mahdiani et al. 2010) |
| `add_trunc` (K) | operand-truncation adder | re-derived from an earlier Apache-2.0 cell (`arith_cell_add_truncated_lsb_4`, Copyright 2026 Garrett Gagnon): 32-bit wrapping with `K = 4` fixed there; rewritten here as signed with a growth bit and settable `K` |
| `add_seg` (S) | segmented (carry-cut) adder | re-derived from an earlier Apache-2.0 cell (`arith_cell_add_carry_skip_8`, Copyright 2026 Garrett Gagnon): four 8-bit segments of a 32-bit add; rewritten here as signed with settable `S` and an exact top segment (equal-segment structure of Mohapatra et al.'s ESA) |
| `mul_bam` (V, H) | broken-array multiplier on magnitudes | written from the published description (Mahdiani et al. 2010) |
| `mul_mitchell` | Mitchell logarithmic multiplier | written from the published algorithm (Mitchell 1962) |
| `mul_cmp42` (K) | one layer of approximate 4:2 compressors in the K low columns | compressor logic from Table III of Momeni et al. 2015 (Design 2); its placement is this library's own, not the paper's Dadda multipliers |

No third-party RTL or vendor IP was copied into this library; every cell was written or
rewritten from scratch to this repository's port contract and `hardware-style.md`.

## Notes on behaviour

- **`mul_cmp42` and zero operands.** Design 2's compressor outputs `sum' = 1` for four zero
  inputs (Table III lists the +1). Every all-zero group in a compressed column therefore
  adds its column weight, so `0 * x` is 8 at K = 4 and 56 at K = 6: 511 of the 511 pairs
  with a zero exact product err from K = 4 up. Int8 activations have many zeros and small
  values, so this cell is a cautionary point in the catalogue, not a recommendation.
- **Sign-magnitude cells** (`mul_udm`, `mul_bam`, `mul_mitchell`, `mul_cmp42`) never change
  the sign of a product, so their error is symmetric in sign and their mean error over
  uniform signed inputs is 0. `mul_udm`, `mul_bam` and `mul_mitchell` err only towards
  zero in magnitude; `mul_cmp42` errs both ways and mostly away from zero (at K = 6:
  35,456 pairs above the exact magnitude, 10,688 below, mean +13.56 in magnitude).
  The two's complement cells that drop bits or carries (`mul_trunc6`, `add_trunc`,
  `add_seg`) never round up, hence their negative bias; `add_loa4` errs both ways
  (bias +0.25).
- **`mul_mitchell`** is exact when either operand is a power of two and never more than
  1/9 below the exact magnitude (reached, e.g., at 3 x 3 = 8).

## Reproducing

```bash
export PATH=<conda-prefix>/envs/asparse-hw/bin:$PATH ASP_VENDOR_JOBS=2
asp replay synthetic build/cap --name syn
for op in add mul; do
  asp replay run $(python -m agentsparse.harness.cells --grid $op) --capture build/cap/syn.npz \
    --build build/cat_$op --records catalogue.jsonl --study cell-library \
    --scope cell --through synth --no-asic --clk-mhz 300
done
python -m agentsparse.harness.cells --records catalogue.jsonl --markdown
```
