// Module:     mp_checksum
// Function:   Order-sensitive checksum of the output stream: each accepted (OUT_W) beat is
//             folded to 32 bits (XOR of its words), then s1 += fold, s2 += s1; checksum =
//             {s2, s1}.
// Golden:     model/checksum.py::fletcher64
// Latency:    2 cycles from an accepted beat to the updated checksum (fold, then sums)
// Interfaces: clear [pulse]: clear (zero both sums, at job start);
//             beat [valid-only]: beat_valid, beat_data (a beat the consumer accepted, no
//               handshake);
//             status [level]: checksum, idle (idle: no beat in flight)
// Parameters: OUT_W, CSUM_W, FOLD_W
`include "mp_params.svh"

module mp_checksum (
    input logic clk,
    input logic rst_n,

    input logic                 clear,
    input logic                 beat_valid,
    input logic [`MP_OUT_W-1:0] beat_data,

    output logic [`MP_CSUM_W-1:0] checksum,
    output logic                  idle
);

  localparam int unsigned WORDS = `MP_OUT_W / `MP_FOLD_W;  // fold words per output beat

  logic [`MP_FOLD_W-1:0] fold;
  logic [`MP_FOLD_W-1:0] fold_q, fold_d;
  logic fv_q, fv_d;  // fold_q holds a beat
  logic [`MP_FOLD_W-1:0] s1_q, s1_d, s2_q, s2_d;

  always_comb begin
    fold = '0;
    for (int unsigned k = 0; k < WORDS; k++) fold = fold ^ beat_data[`MP_FOLD_W*k+:`MP_FOLD_W];
  end

  always_comb begin
    fold_d = fold;
    fv_d   = beat_valid && !clear;
    s1_d   = s1_q;
    s2_d   = s2_q;
    if (clear) begin
      s1_d = '0;
      s2_d = '0;
    end else if (fv_q) begin
      s1_d = s1_q + fold_q;
      s2_d = s2_q + s1_q + fold_q;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      fold_q <= '0;
      fv_q   <= 1'b0;
      s1_q   <= '0;
      s2_q   <= '0;
    end else begin
      fold_q <= fold_d;
      fv_q   <= fv_d;
      s1_q   <= s1_d;
      s2_q   <= s2_d;
    end
  end

  assign checksum = {s2_q, s1_q};
  assign idle = !fv_q;

endmodule : mp_checksum
