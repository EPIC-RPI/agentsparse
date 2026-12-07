// Module:     select_filter
// Function:   Second-pass keep decision, in index order: keeps an element whose magnitude
//             is above T, and one equal to T while fewer than take such elements were
//             kept (ties go to the lower index). Exactly K elements of a vector are kept.
// Golden:     model/topk_matvec.py::select_keep
// Latency:    combinational keep; the tie count includes an element from the next cycle
// Interfaces: in (in_valid, in_mag), no handshake; keep out (combinational);
//             clear (pulse) before each vector; thr / take static during a vector
// Parameters: MAG_W, CNT_W

`include "params.svh"

module select_filter (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              clear,
    input  logic [`MAG_W-1:0] thr,
    input  logic [`CNT_W-1:0] take,
    input  logic              in_valid,
    input  logic [`MAG_W-1:0] in_mag,
    output logic              keep
);

  logic [`CNT_W-1:0] ties_d, ties_q;  // elements equal to T kept so far
  logic tie_kept;  // this element equals T and still fits in take

  always_comb begin
    tie_kept = in_valid && in_mag == thr && ties_q < take;
    keep     = (in_valid && in_mag > thr) || tie_kept;
    ties_d   = ties_q;
    if (clear) ties_d = '0;
    else if (tie_kept) ties_d = ties_q + 1'b1;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) ties_q <= '0;
    else ties_q <= ties_d;
  end

endmodule
