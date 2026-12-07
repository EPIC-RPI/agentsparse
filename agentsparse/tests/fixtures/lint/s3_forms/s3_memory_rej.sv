// Module:     s3_memory_rej
// Function:   Lint fixture: the nearest neighbours of S3 (v1.3) storage: a read at a
//             computed address, a read with logic after it, a write of computed data,
//             a variable select of a combinational vector (a multiplexer, not
//             storage), a storage word written inside a concatenation. Each S3 line
//             is marked.
// Golden:     model/demo.py::s3_memory_rej
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s3_memory_rej #(
    parameter int W  = 8,  // word width
    parameter int AW = 2   // address width
) (
    input  logic          clk,
    input  logic          we,
    input  logic          re,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] y
);
  localparam int WORDS = 1 << AW;  // words of the memory
  logic [W-1:0] mem_q[WORDS];
  logic [W-1:0] vec;
  logic [W-1:0] rd_q, inc_q, cat_q;
  logic bit_q;

  assign vec = wdata;

  always_ff @(posedge clk) begin
    if (we) mem_q[waddr] <= wdata + 1'b1;  // S3
    if (re) rd_q <= mem_q[raddr+1'b1];  // S3
    if (re) inc_q <= mem_q[raddr] + 1'b1;  // S3
    if (re) bit_q <= vec[raddr];  // S3
  end

  always_ff @(posedge clk) begin
    if (re) {mem_q[raddr], cat_q} <= {wdata, wdata};  // S3
  end

  assign y = rd_q ^ inc_q ^ {W{bit_q}} ^ cat_q;
endmodule
