// Properties: keep_filter (asp prove keep_filter; live assertions in every simulation)
//
// Both streams keep the valid/ready contract; an input is accepted within three cycles
// when the output side withholds ready at most two; and the output stream is the input
// stream filtered, element by element and in order: |x| >= threshold gives (x, keep 1),
// anything else (0, keep 0). The filter is written here from the contract, not copied
// from the RTL; it uses the threshold of the cycle an element is accepted, so the
// threshold may change between streams.

module keep_filter_props #(
    parameter int unsigned DW = 1,  // element bits
    parameter int unsigned TW = 1   // threshold bits
) (
    input logic                 clk,
    input logic                 rst_n,
    input logic        [TW-1:0] threshold,
    input logic                 in_valid,
    input logic                 in_ready,
    input logic signed [DW-1:0] in_data,
    input logic                 out_valid,
    input logic                 out_ready,
    input logic signed [DW-1:0] out_data,
    input logic                 out_keep
);

  logic signed [DW:0] wide;  // in_data, one bit wider: |most negative| fits
  logic        [DW:0] mag;
  logic               keep;
  logic        [DW:0] want;  // {element out, keep} for this input

  always_comb begin
    wide = (DW + 1)'(in_data);
    mag  = wide < 0 ? -wide : wide;
    keep = mag >= (DW + 1)'(threshold);
    want = {keep ? in_data : DW'(0), keep};
  end

  asp_stream_in_chk #(.W(DW), .WAIT(3)) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data(in_data)
  );
  asp_stream_out_chk #(.W(DW + 1), .FAIR(2)) u_out_chk (
      .clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_data, out_keep})
  );
  asp_stream_order_chk #(.W(DW + 1), .HOLD(1)) u_order_chk (
      .clk, .rst_n, .in_valid, .in_ready, .in_data(want),
      .out_valid, .out_ready, .out_data({out_data, out_keep})
  );

endmodule

bind keep_filter keep_filter_props #(.DW($bits(in_data)), .TW($bits(threshold))) u_props (.*);
