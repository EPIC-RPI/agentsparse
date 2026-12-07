// Module:     st_checksum
// Function:   Order-sensitive checksum of the output stream: each accepted OUT_W word is
//             folded to 32 bits (XOR of its 32-bit chunks), then s1 += fold, s2 += s1;
//             checksum = {s2, s1}.
// Golden:     model/checksum.py::fletcher
// Latency:    1 cycle from an accepted word to the updated checksum
// Interfaces: clear [pulse]: clear (zero both sums, at job start);
//             beat [valid-only]: beat_valid, beat_data (a word the consumer accepted, no
//               handshake);
//             checksum [level]: checksum
// Parameters: OUT_W, OUT_FOLDS, CSUM_W, FOLD_W
`include "st_params.svh"

module st_checksum (
    input logic clk,
    input logic rst_n,

    input logic                 clear,
    input logic                 beat_valid,
    input logic [`ST_OUT_W-1:0] beat_data,

    output logic [`ST_CSUM_W-1:0] checksum
);

  localparam int unsigned PAD_W = `ST_OUT_FOLDS * `ST_FOLD_W;  // word zero-extended to chunks

  logic [PAD_W-1:0] padded;
  logic [`ST_FOLD_W-1:0] fold;
  logic [`ST_FOLD_W-1:0] s1_q, s1_d, s2_q, s2_d;

  assign padded = PAD_W'(beat_data);

  always_comb begin
    fold = '0;
    for (int unsigned k = 0; k < `ST_OUT_FOLDS; k++) begin
      fold = fold ^ padded[`ST_FOLD_W*k+:`ST_FOLD_W];
    end
  end

  always_comb begin
    s1_d = s1_q;
    s2_d = s2_q;
    if (clear) begin
      s1_d = '0;
      s2_d = '0;
    end else if (beat_valid) begin
      s1_d = s1_q + fold;
      s2_d = s2_q + s1_q + fold;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s1_q <= '0;
      s2_q <= '0;
    end else begin
      s1_q <= s1_d;
      s2_q <= s2_d;
    end
  end

  assign checksum = {s2_q, s1_q};

endmodule : st_checksum
