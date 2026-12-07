// Module:     b19_fifo_overflow
// Function:   DEPTH-entry FIFO.
// Golden:     model/snip.py::b19_fifo_overflow
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data; out [stream]: out_valid, out_ready, out_data
// Parameters: W, DEPTH, AW

module b19_fifo_overflow #(
    parameter int W     = 8,  // width
    parameter int DEPTH = 4,  // entries
    parameter int AW    = 2   // pointer width, log2(DEPTH)
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);

  logic [W-1:0] mem[DEPTH];  // storage
  logic [AW-1:0] wp_d, wp_q, rp_d, rp_q;  // pointers
  logic [AW:0] cnt_d, cnt_q;  // occupancy
  logic push, pop;  // transfers

  always_comb begin
    out_valid = cnt_q != '0;
    out_data  = mem[rp_q];
    pop       = out_valid && out_ready;
    in_ready  = cnt_q <= (AW + 1)'(DEPTH);
    push      = in_valid && in_ready;
    wp_d      = wp_q;
    rp_d      = rp_q;
    if (push) begin
      wp_d        = wp_q + 1'b1;
    end
    if (pop) rp_d = rp_q + 1'b1;
    cnt_d = cnt_q + (AW + 1)'(push) - (AW + 1)'(pop);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      wp_q  <= '0;
      rp_q  <= '0;
      cnt_q <= '0;
    end else begin
      wp_q  <= wp_d;
      rp_q  <= rp_d;
      cnt_q <= cnt_d;
    end
  end

  always_ff @(posedge clk) begin
    if (push) mem[wp_q] <= in_data;
  end

endmodule
