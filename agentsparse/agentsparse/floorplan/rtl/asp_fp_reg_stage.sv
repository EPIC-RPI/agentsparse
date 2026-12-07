// Module:     asp_fp_reg_stage
// Function:   One register on a wire that crosses a die (SLR) boundary: q is d one
//             cycle late. A chain of these, each placed in the next SLR by the
//             floorplan's pblocks, carries a scalar or a start/done wire across the dies
//             one hop per cycle (asp floorplan apply inserts them).
// Golden:     model/asp_fp_reg_stage.py::reg_stage
// Latency:    1 cycle (d in cycle t -> q in cycle t+1), registered
// Interfaces: in [level]: d;
//             out [level]: q (registered)
// Parameters: none (module parameter WIDTH, set by each instance)
//
// Not reset: a scalar or a control wire is valid again one cycle after its source is.
// Each stage must stay a cell of its own that a pblock can hold: asp floorplan apply
// writes keep_hierarchy and dont_touch on every instance (in the generated top, so this
// file states intent only), and shreg_extract = "no" here keeps a chain from becoming one
// shift register (one site, so one SLR).

module asp_fp_reg_stage #(
    parameter int unsigned WIDTH = 1  // bits carried
) (
    input logic clk,

    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);
  // why: flops, never a shift register: each stage of a chain sits in another SLR
  (* shreg_extract = "no" *) logic [WIDTH-1:0] stage_q;

  always_ff @(posedge clk) begin
    stage_q <= d;
  end

  assign q = stage_q;
endmodule
