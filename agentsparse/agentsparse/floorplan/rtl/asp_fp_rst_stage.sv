// Module:     asp_fp_rst_stage
// Function:   The reset of one SLR: the kernel's synchronous active-low reset, registered
//             once inside that SLR, so the reset reaches the SLR's tasks and FIFOs from a
//             flop placed beside them instead of fanning out from the platform's reset
//             block in another die (asp floorplan apply, rule 4).
// Golden:     model/asp_fp_rst_stage.py::rst_stage
// Latency:    1 cycle (rst_n in cycle t -> stage_rst_n in cycle t+1), registered
// Interfaces: reset in [level]: rst_n (synchronous, active low);
//             reset out [level]: stage_rst_n (registered, active low)
// Parameters: none
//
// The same flop as the library's asp_rst_bridge, kept as a cell of its own: the stages
// of all SLRs register the same input, and synthesis would merge them into one, so asp
// floorplan apply writes keep_hierarchy and dont_touch on every instance.

module asp_fp_rst_stage (
    input  logic clk,
    input  logic rst_n,
    output logic stage_rst_n
);
  logic rst_q;

  always_ff @(posedge clk) begin
    if (!rst_n) rst_q <= 1'b0;
    else rst_q <= 1'b1;
  end

  assign stage_rst_n = rst_q;
endmodule
