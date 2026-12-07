// Fixture: a generate loop of six lanes, each a registered sum of its input word and a
// shared offset; lane 3 adds `alt` instead (the same expression, wired differently).
module fx_fold (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic [47:0] in_words,
    input  logic [7:0]  offset,
    input  logic [7:0]  alt,
    output logic [47:0] out_words
);
  logic [7:0] sum_q[6];
  for (genvar i = 0; i < 6; i++) begin : g_lane
    logic [7:0] sum_d;
    assign sum_d = in_words[i*8+:8] + (i == 3 ? alt : offset);
    always_ff @(posedge clk) begin
      if (!rst_n) sum_q[i] <= '0;
      else if (en) sum_q[i] <= sum_d;
    end
    assign out_words[i*8+:8] = sum_q[i];
  end
endmodule
