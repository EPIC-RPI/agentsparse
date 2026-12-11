// Module:     spa_psplit
// Function:   Cuts each plane beat into its tokens' planes for spa_planes, which takes one
//             token per plane beat: at D = 64 a 2-bit plane of a token is half a beat, so a
//             plane beat leaves as two beats, each the token's 2 D plane bits in the low
//             bits (the rest zero) with index 2 idx + h; header, raw and end beats pass
//             unchanged. At D = 128 (one token per beat) the module is wires.
// Golden:     model/op_spa.py::split_planes
// Latency:    1 cycle (the output register; D = 128: 0); PER cycles per plane beat
//             (PER = BEAT_W / 2 D tokens a beat), one per other beat
// Interfaces: in [stream]: in_valid, in_ready, in_data, in_kind, in_idx, in_np, in_ntok;
//             o [stream]: o_valid, o_ready, o_data, o_kind, o_idx, o_np, o_ntok
// Parameters: D, T, BEAT_W
`include "mp_params.svh"
`include "params.svh"

module spa_psplit #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned IDX_W = 7,  // bits of a beat index within a part
    parameter int unsigned TV_W = $clog2(`T + 1)  // bits of a valid-token count
) (
    input logic clk,
    input logic rst_n,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic [           1:0] in_kind,
    input  logic [     IDX_W-1:0] in_idx,
    input  logic [      NP_W-1:0] in_np,
    input  logic [      TV_W-1:0] in_ntok,

    output logic                  o_valid,
    input  logic                  o_ready,
    output logic [`MP_BEAT_W-1:0] o_data,
    output logic [           1:0] o_kind,
    output logic [     IDX_W-1:0] o_idx,
    output logic [      NP_W-1:0] o_np,
    output logic [      TV_W-1:0] o_ntok
);

  localparam int unsigned BW = `MP_BEAT_W;  // bits of a beat
  localparam int unsigned TPW = 2 * D;  // bits of one token's 2-bit plane
  localparam int unsigned PER = BW / TPW;  // tokens of a plane beat (1 at D = 128, 2 at 64)
  localparam logic [1:0] P_PLANE = 2'd1;  // the plane part (spa_route)

  if (BW % TPW != 0 || PER < 1) begin : gen_check
    $error("spa_psplit: a token's plane (2 D bits) divides the beat (contract 4: D 64 or 128)");
  end

  if (PER == 1) begin : gen_wires
    assign in_ready = o_ready;
    assign o_valid  = in_valid;
    assign o_data   = in_data;
    assign o_kind   = in_kind;
    assign o_idx    = in_idx;
    assign o_np     = in_np;
    assign o_ntok   = in_ntok;
    logic unused;
    assign unused = &{1'b0, clk, rst_n};
  end else begin : gen_split
    localparam int unsigned H_W = $clog2(PER);  // bits of a token within its beat

    logic full_q, full_d, last;
    logic [H_W-1:0] h_q, h_d;  // the token of the held plane beat on the output
    logic [BW-1:0] data_q, data_d;
    logic [1:0] kind_q, kind_d;
    logic [IDX_W-1:0] idx_q, idx_d;
    logic [NP_W-1:0] np_q, np_d;
    logic [TV_W-1:0] ntok_q, ntok_d;

    // the held beat leaves with this output beat: any beat but a plane beat at once, a
    // plane beat with its last token
    assign last     = (kind_q != P_PLANE) || (h_q == H_W'(PER - 1));
    assign in_ready = !full_q || (o_ready && last);

    always_comb begin
      full_d = full_q;
      h_d    = h_q;
      {data_d, kind_d, idx_d, np_d, ntok_d} = {data_q, kind_q, idx_q, np_q, ntok_q};
      if (o_valid && o_ready) begin
        full_d = !last;
        h_d    = last ? '0 : h_q + H_W'(1);
      end
      if (in_valid && in_ready) begin
        full_d = 1'b1;
        h_d    = '0;
        {data_d, kind_d, idx_d, np_d, ntok_d} = {in_data, in_kind, in_idx, in_np, in_ntok};
      end
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        full_q <= 1'b0;
        h_q    <= '0;
        data_q <= '0;
        kind_q <= '0;
        idx_q  <= '0;
        np_q   <= '0;
        ntok_q <= '0;
      end else begin
        full_q <= full_d;
        h_q    <= h_d;
        data_q <= data_d;
        kind_q <= kind_d;
        idx_q  <= idx_d;
        np_q   <= np_d;
        ntok_q <= ntok_d;
      end
    end

    assign o_valid = full_q;
    assign o_data  = (kind_q == P_PLANE) ? BW'(data_q[h_q*TPW+:TPW]) : data_q;
    assign o_idx   = (kind_q == P_PLANE) ? IDX_W'({idx_q, h_q}) : idx_q;
    assign o_kind  = kind_q;
    assign o_np    = np_q;
    assign o_ntok  = ntok_q;
  end

endmodule : spa_psplit
