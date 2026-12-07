// Module:     asp_tie_select
// Function:   Stream filter for the top-k pass: keeps, in arrival order, every element
//             whose magnitude is above thr and the first take elements equal to thr,
//             and drops the rest. load (a pulse between frames) sets thr and the tie
//             budget take; each kept tie counts the budget down.
// Golden:     model/asp_tie_select.py::tie_select
// Latency:    1 cycle (an element accepted in cycle t is offered from t+1); one element
//             per cycle; the input stalls only while the output register is held
// Interfaces: cfg [level]: load (pulse, no element accepted in that cycle), thr, take;
//             in [stream]: in_valid, in_ready, in_mag, in_data;
//             out [stream]: out_valid, out_ready, out_data
// Parameters: none (module parameters MAG_W, CNT_W, DW, set by each instance)
//
// Lifted from the decision of the operator harness's top-k selection pass
// (topk_matvec/hw/rtl/tkm_select.sv: the tie budget counted down, no comparison with
// take), as a stream stage instead of a buffer walker.

module asp_tie_select #(
    parameter int unsigned MAG_W = 4,  // bits of a magnitude (and of thr)
    parameter int unsigned CNT_W = 8,  // bits of the tie budget take
    parameter int unsigned DW = 8  // payload bits
) (
    input logic clk,
    input logic rst_n,

    input logic             load,
    input logic [MAG_W-1:0] thr,
    input logic [CNT_W-1:0] take,

    input  logic             in_valid,
    output logic             in_ready,
    input  logic [MAG_W-1:0] in_mag,
    input  logic [   DW-1:0] in_data,

    output logic          out_valid,
    input  logic          out_ready,
    output logic [DW-1:0] out_data
);

  logic [MAG_W-1:0] thr_q, thr_d;  // the frame's k-th largest magnitude
  logic [CNT_W-1:0] rem_q, rem_d;  // ties still to keep
  logic valid_q, valid_d;  // the output register holds a kept element
  logic [DW-1:0] data_q, data_d;
  logic tie, keep, fire;

  assign tie      = (in_mag == thr_q) && (rem_q != '0);
  assign keep     = (in_mag > thr_q) || tie;
  assign in_ready = (!valid_q || out_ready) && !load;
  assign fire     = in_valid && in_ready;

  always_comb begin
    thr_d   = thr_q;
    rem_d   = rem_q;
    valid_d = valid_q && !out_ready;
    data_d  = data_q;
    if (fire && keep) begin
      valid_d = 1'b1;
      data_d  = in_data;
    end
    if (fire && tie) rem_d = rem_q - 1'b1;
    if (load) begin
      thr_d = thr;
      rem_d = take;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      thr_q   <= '0;
      rem_q   <= '0;
      valid_q <= 1'b0;
    end else begin
      thr_q   <= thr_d;
      rem_q   <= rem_d;
      valid_q <= valid_d;
    end
  end

  always_ff @(posedge clk) begin  // datapath register: valid only with valid_q
    data_q <= data_d;
  end

  assign out_valid = valid_q;
  assign out_data  = data_q;

endmodule
