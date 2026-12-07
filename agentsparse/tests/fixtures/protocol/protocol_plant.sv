// Module:     protocol_plant
// Function:   Test fixture for the protocol monitor: a registered stream stage with a
//             selectable planted handshake bug, an asp_fifo, and request/response ports the
//             testbench drives (a planted response error comes from the testbench).
// Golden:     none (structural)
// Latency:    1 cycle (the stage register)
// Interfaces: bug (0 none, 1 drop out_valid while stalled, 2 change out_data while
//             stalled, 3 toggle out_last while stalled); in_*/out_* (the stage); push_*,
//             pop_*, count (the FIFO); req_*, rsp_* (observed only, always ready)
// Parameters: none (module parameter W, the payload width)

module protocol_plant #(
    parameter int unsigned W = 16  // payload bits
) (
    input logic clk,
    input logic rst_n,

    input logic [1:0] bug,

    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    input  logic         in_last,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data,
    output logic         out_last,

    input  logic         push_valid,
    output logic         push_ready,
    input  logic [W-1:0] push_data,
    output logic         pop_valid,
    input  logic         pop_ready,
    output logic [W-1:0] pop_data,
    output logic [  2:0] count,

    input  logic         req_valid,
    output logic         req_ready,
    input  logic [W-1:0] req_addr,
    input  logic [  4:0] req_beats,
    input  logic [  1:0] req_tag,
    input  logic         rsp_valid,
    output logic         rsp_ready,
    input  logic [W-1:0] rsp_data,
    input  logic [  1:0] rsp_tag,
    input  logic         rsp_last
);

  localparam logic [1:0] DROP = 1, CHANGE = 2, TOGGLE = 3;  // the planted bugs

  logic ov_q, ov_d, ol_q, ol_d;
  logic [W-1:0] od_q, od_d;
  logic stalled;

  assign in_ready = !ov_q || out_ready;
  assign stalled  = ov_q && !out_ready;

  always_comb begin
    ov_d = ov_q && !out_ready;
    od_d = od_q;
    ol_d = ol_q;
    if (in_valid && in_ready) begin
      ov_d = 1'b1;
      od_d = in_data;
      ol_d = in_last;
    end else if (stalled && bug == DROP) begin
      ov_d = 1'b0;
    end else if (stalled && bug == CHANGE) begin
      od_d = od_q + W'(1);
    end else if (stalled && bug == TOGGLE) begin
      ol_d = !ol_q;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ov_q <= 1'b0;
      od_q <= '0;
      ol_q <= 1'b0;
    end else begin
      ov_q <= ov_d;
      od_q <= od_d;
      ol_q <= ol_d;
    end
  end

  assign out_valid = ov_q;
  assign out_data  = od_q;
  assign out_last  = ol_q;

  asp_fifo #(
      .WIDTH(W),
      .DEPTH(4)
  ) u_fifo (
      .clk,
      .rst_n,
      .push_valid,
      .push_ready,
      .push_data,
      .pop_valid,
      .pop_ready,
      .pop_data,
      .count
  );

  assign req_ready = 1'b1;
  assign rsp_ready = 1'b1;

  logic unused;
  assign unused = &{1'b0, req_addr, req_beats, req_tag, rsp_data, rsp_tag, rsp_last,
                    req_valid, rsp_valid};

endmodule : protocol_plant
