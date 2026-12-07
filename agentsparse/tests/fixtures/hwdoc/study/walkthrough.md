# Walkthrough: hwdoc fixture

The fixture: `fx_top` feeds `fx_lane` copies from an `asp_fifo`.

## fx_top

**What.** Pops a word from `u_fifo` every cycle `pop_valid` is high and counts it in
`count`; see `hw/rtl/fx_top.sv:20` and `model/fx.py::top`. The lanes read `pop_data`.
The ghost signal `no_such_signal` is not in the design, nor is `missing.sv:3`.

## fx_lane

**What.** Adds `in_data` to `acc` (`acc_q + in_data`) when `in_valid`; see
`u_lane.acc` from the top and the golden `lane`.
