// Module:     asp_fx_stream
// Function:   A valid/ready face on one of the vendored fable5_llm serial units, fx_recip
//             (RSQRT = 0: 1/x) or fx_rsqrt (RSQRT = 1: 1/sqrt(x)): an input is taken only
//             while the unit is idle and its last result has left, so no start is ever
//             dropped, and the result is held until taken. The value in is
//             in_v * 2**-in_p (in_v nonzero); out is out_r * 2**-30 * 2**out_e.
// Golden:     model/asp_fx_stream.py::fx_stream
// Latency:    23 + 9*RSQRT cycles from the input transfer to out_valid (recip 23, rsqrt
//             32: the unit's 22 or 31 from start to done, and one for the held flag); one
//             result every 23 or 32 cycles at most
// Interfaces: in [stream]: in_valid, in_ready, in_v, in_p (in_v nonzero: 0 has no result);
//             out [stream]: out_valid, out_ready, out_r, out_e (out_e signed)
// Parameters: none (module parameters RSQRT and ROM_FILE, the absolute path of the
//             unit's ROM file: model/fable5_fx.py::rom_file)
//
// The unit keeps its result registers unchanged from done until its next start, and the
// next start waits for the output to be taken, so the payload needs no register here.

module asp_fx_stream #(
    parameter bit RSQRT = 1'b0,  // 0: fx_recip, 1: fx_rsqrt
    parameter string ROM_FILE = "",  // absolute path of the unit's seed ROM (.hex)
    localparam int unsigned V_W = 48,  // the units' port widths: v, p, r (Q30), e
    localparam int unsigned P_W = 6,
    localparam int unsigned R_W = 32,
    localparam int unsigned E_W = 8
) (
    input logic clk,
    input logic rst_n,

    input  logic           in_valid,
    output logic           in_ready,
    input  logic [V_W-1:0] in_v,
    input  logic [P_W-1:0] in_p,

    output logic           out_valid,
    input  logic           out_ready,
    output logic [R_W-1:0] out_r,
    output logic [E_W-1:0] out_e
);

  logic busy_q, busy_d;  // a job is in the unit
  logic held_q, held_d;  // its result waits for out_ready
  logic start, done;

  assign in_ready = !busy_q && (!held_q || out_ready);
  assign start = in_valid && in_ready;
  assign out_valid = held_q;

  always_comb begin
    busy_d = busy_q;
    held_d = held_q;
    if (held_q && out_ready) held_d = 1'b0;
    if (start) busy_d = 1'b1;
    if (done) begin  // done only while busy: the unit was started by start alone
      busy_d = 1'b0;
      held_d = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy_q <= 1'b0;
      held_q <= 1'b0;
    end else begin
      busy_q <= busy_d;
      held_q <= held_d;
    end
  end

  if (RSQRT) begin : gen_rsqrt
    fx_rsqrt #(
        .ROM_FILE(ROM_FILE)
    ) u_unit (
        .clk  (clk),
        .rstn (rst_n),
        .start(start),
        .v    (in_v),
        .p_in (in_p),
        .done (done),
        .r_out(out_r),
        .e_out(out_e)
    );
  end else begin : gen_recip
    fx_recip #(
        .ROM_FILE(ROM_FILE)
    ) u_unit (
        .clk  (clk),
        .rstn (rst_n),
        .start(start),
        .v    (in_v),
        .p_in (in_p),
        .done (done),
        .r_out(out_r),
        .e_out(out_e)
    );
  end

endmodule
