# approx-mul

## Unit
An 8x8 signed approximate multiplier described at the logic level: partial products are
generated exactly; the K least-significant columns of the partial-product array are not
compressed with adders but reduced with a bitwise OR per column (no carries out of those
columns), and a constant correction term may be added. K is the design parameter (0 is the
exact multiplier). The researcher has this as a sketch, not a netlist: making it precise is
part of the job. If the framework's cell library already has something close, say so and
use it as the comparison point, but build this one as specified.

## Landing spot
The multipliers of an int8 multiply-accumulate array (the framework's replay core).

## Workload
TinyLlama-1.1B `mlp.down_proj` (int8 activations and weights), wikitext. Captured vectors
for the hardware from `tmi capture`.

## Baseline
The exact 8x8 multiplier in the same core.

## Questions
1. Exhaustive error metrics for K = 2, 4, 6, 8, with and without the correction term.
2. Area and timing of the cell and of a 16-lane core, at 300 MHz on the FPGA and in ASAP7,
   against exact.
3. Perplexity when the cell replaces exact multiplication, for the K values worth
   considering, at least on a subset of layers. Where is the knee?
4. Is there a K where the area saving is worth the accuracy cost? A direct answer.

## Limits
Stop at out-of-context place and route and ASAP7 post-route; no bitstream.
