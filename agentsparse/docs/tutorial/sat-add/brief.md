# sat-add

## Unit
"An adder for two signed 8-bit activations that clamps to the int8 range instead of
wrapping around." y = min(max(a + b, -128), 127). Open to design: nothing, it is a
learning example.

## Landing spot
unknown

## Workload
Uniform random int8 pairs plus the overflow corners.

## Baseline
The same unit with saturation off (a plain wrap-around adder), `SATURATE = 0`.

## Questions
1. LUTs and WNS at 300 MHz, against the wrap-around adder.
2. Cycles per element in simulation.

## Limits
Stop at `synth_fpga`. No bitstream, no card, no GPU. Visibility: open.
