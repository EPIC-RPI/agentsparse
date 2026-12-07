// Module:     sparsify_hls
// Function:   The hls worked example as a unit: the RTL Vitis HLS generates from
//             hw/hls/sparsify_hls.cpp (module sparsify_hls_gen_sparsify_hls, written by
//             `asp regress` into build/<point>/hls/rtl/), with its AXI-stream, clock
//             and reset port names mapped to the house names, the byte-padded stream
//             words cut to their fields. Wiring only.
// Golden:     model/sparsify.py::sparsify_stream
// Latency:    the generated pipeline's depth (csynth report) plus one register slice on
//             each stream; one element per cycle when the output is not stalled
// Interfaces: threshold [static]: threshold (held while a stream runs);
//             in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data, out_keep (reset: out_valid
//               zero);
//             kept count [level]: kept_count (kept elements since reset, this cycle's
//               output included once it is accepted into the pipeline)
// Parameters: DATA_W, THRESH_W, COUNT_W

`include "params.svh"

module sparsify_hls (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic        [`THRESH_W-1:0] threshold,
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic signed [  `DATA_W-1:0] in_data,
    output logic                        out_valid,
    input  logic                        out_ready,
    output logic signed [  `DATA_W-1:0] out_data,
    output logic                        out_keep,
    output logic        [ `COUNT_W-1:0] kept_count
);

  localparam int unsigned BYTE = 8;  // AXI-stream TDATA is a whole number of bytes
  localparam int unsigned IN_TW = (`DATA_W + BYTE - 1) / BYTE * BYTE;  // in TDATA bits
  localparam int unsigned OUT_TW = (`DATA_W + 1 + BYTE - 1) / BYTE * BYTE;  // keep + data

  logic [ IN_TW-1:0] in_tdata;
  logic [OUT_TW-1:0] out_tdata;

  // the element sign-extended to the byte-padded word (the core reads its low DATA_W bits)
  assign in_tdata = IN_TW'(in_data);

  sparsify_hls_gen_sparsify_hls u_core (
      .ap_clk      (clk),
      .ap_rst_n    (rst_n),
      .in_s_TDATA  (in_tdata),
      .in_s_TVALID (in_valid),
      .in_s_TREADY (in_ready),
      .out_s_TDATA (out_tdata),
      .out_s_TVALID(out_valid),
      .out_s_TREADY(out_ready),
      .threshold   (threshold),
      .kept_count  (kept_count)
  );

  assign out_data = out_tdata[`DATA_W-1:0];
  assign out_keep = out_tdata[`DATA_W];

  logic unused;
  assign unused = &{1'b0, out_tdata};

endmodule
