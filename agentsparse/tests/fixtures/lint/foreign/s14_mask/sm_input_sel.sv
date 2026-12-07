// Module:     sm_input_sel
// Function:   Selects the one-hot valid by an input, not by a reset register.
// Golden:     model/fixture.py::sm_input_sel
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_ch; out [stream]: out_valid, out_ready
// Parameters: N_CH, CH_BITS

module sm_input_sel #(
    parameter int N_CH    = 4,  // channels
    parameter int CH_BITS = 2   // bits of a channel number
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    output logic               in_ready,
    input  logic [CH_BITS-1:0] in_ch,
    output logic [   N_CH-1:0] out_valid,
    input  logic [   N_CH-1:0] out_ready
);

  logic v_d, v_q;  // a request is held
  logic [CH_BITS-1:0] ch_d, ch_q;  // its channel (no reset)
  logic fire;  // the held request is taken

  assign fire     = v_q && |(out_ready & out_valid);
  assign in_ready = !v_q || fire;

  always_comb begin
    v_d  = v_q;
    ch_d = ch_q;
    if (in_valid && in_ready) begin
      v_d  = 1'b1;
      ch_d = in_ch;
    end else if (fire) begin
      v_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= 1'b0;
    else v_q <= v_d;
  end

  always_ff @(posedge clk) begin
    ch_q <= ch_d;
  end

  assign out_valid = in_valid ? (N_CH'(1) << ch_q) : '0;

endmodule
