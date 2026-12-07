// Module:     vb_top
// Function:   Two vb_first instances on the halves of a word: our own module above our
//             own module above a vendored cell that imports a package.
// Golden:     none (lint fixture)
// Latency:    1 cycle
// Interfaces: in [level]: bits; out [level]: lo_idx, hi_idx, lo_none, hi_none
// Testbench:  none (lint fixture)
// Parameters: none
module vb_top (
    input  logic       clk,
    input  logic [7:0] bits,
    output logic [1:0] lo_idx,
    output logic [1:0] hi_idx,
    output logic       lo_none,
    output logic       hi_none
);

  vb_first #(.N(4)) u_lo (
      .clk,
      .bits(bits[3:0]),
      .idx (lo_idx),
      .none(lo_none)
  );

  vb_first #(.N(4)) u_hi (
      .clk,
      .bits(bits[7:4]),
      .idx (hi_idx),
      .none(hi_none)
  );

endmodule : vb_top
