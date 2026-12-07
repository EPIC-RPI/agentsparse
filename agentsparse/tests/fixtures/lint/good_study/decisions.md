# Decisions

- The data path is combinational: the gate is one compare and one multiplexer, and a
  register stage would only add a cycle of latency to a unit with no timing pressure at
  the target clock. If synthesis shows negative slack, a stream register goes between the
  gate and the output (a new module, with its own golden function and testbench).
- The counter observes the output stream instead of taking a precomputed "fire" signal,
  so the top stays purely structural.
