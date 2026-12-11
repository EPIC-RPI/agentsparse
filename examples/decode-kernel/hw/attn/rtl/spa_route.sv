// Module:     spa_route
// Function:   Sends each beat of the in-order response stream to its side (c, k or v)
//             by the queued segments (asp_fifo, one per fetch, from spa_sched), with its
//             part, index, planes read and valid tokens (the routing table is in the
//             walkthrough); an end segment becomes an end marker on v. cpl pulses on
//             every request's last response beat.
// Golden:     model/op_spa.py::route_beats
// Latency:    1 cycle (spill_register on the response input); one beat per cycle
// Interfaces: sg [stream]: sg_valid, sg_ready, sg_kind, sg_beats, sg_np, sg_ntok;
//             rsp [stream]: rsp_valid, rsp_ready, rsp_data, rsp_last;
//             cpl [pulse]: cpl;
//             c [stream]: c_valid, c_ready, c_data;
//             k [stream]: k_valid, k_ready, k_data, k_kind, k_idx, k_np, k_ntok;
//             v [stream]: v_valid, v_ready, v_data, v_kind, v_idx, v_np, v_ntok
// Parameters: D, T, SEG_DEPTH, BEAT_W, BEAT_BYTES
`include "mp_params.svh"
`include "params.svh"

module spa_route #(
    parameter int unsigned DEPTH = `SEG_DEPTH,  // segments queued
    parameter int unsigned LEN_W = 18,  // bits of a segment's beats
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned TV_W = $clog2(`T + 1),  // bits of a valid-token count
    parameter int unsigned KIND_W = 3,  // bits of a segment kind
    parameter int unsigned IDX_W = 7  // bits of a beat index within a part (< 64)
) (
    input logic clk,
    input logic rst_n,

    input  logic              sg_valid,
    output logic              sg_ready,
    input  logic [KIND_W-1:0] sg_kind,
    input  logic [ LEN_W-1:0] sg_beats,
    input  logic [  NP_W-1:0] sg_np,
    input  logic [  TV_W-1:0] sg_ntok,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,
    input  logic                  rsp_last,
    output logic                  cpl,

    output logic                  c_valid,
    input  logic                  c_ready,
    output logic [`MP_BEAT_W-1:0] c_data,

    output logic                  k_valid,
    input  logic                  k_ready,
    output logic [`MP_BEAT_W-1:0] k_data,
    output logic [           1:0] k_kind,
    output logic [     IDX_W-1:0] k_idx,
    output logic [      NP_W-1:0] k_np,
    output logic [      TV_W-1:0] k_ntok,

    output logic                  v_valid,
    input  logic                  v_ready,
    output logic [`MP_BEAT_W-1:0] v_data,
    output logic [           1:0] v_kind,
    output logic [     IDX_W-1:0] v_idx,
    output logic [      NP_W-1:0] v_np,
    output logic [      TV_W-1:0] v_ntok
);

  localparam logic [KIND_W-1:0] K_CENT = KIND_W'(0);  // segment kinds (spa_sched)
  localparam logic [KIND_W-1:0] K_RAW = KIND_W'(1);  // a raw page
  localparam logic [KIND_W-1:0] K_HDR = KIND_W'(2);  // a header
  localparam logic [KIND_W-1:0] K_KEY = KIND_W'(3), K_VAL = KIND_W'(4);  // else end
  localparam logic [1:0] P_META = 2'd0, P_PLANE = 2'd1, P_RAW = 2'd2, P_END = 2'(3);
  localparam int unsigned HALF = 2 * `T * `D / `MP_BEAT_BYTES / 2;  // raw beats per operand
  localparam int unsigned SEG_W = KIND_W + LEN_W + NP_W + TV_W;  // a queued segment

  logic hv, hready, sv, sready, to_c, to_k, to_v, take;
  logic [ SEG_W-1:0] head;
  logic [KIND_W-1:0] kind;
  logic [LEN_W-1:0] beats, cnt_q, cnt_d;
  logic [NP_W-1:0] np;
  logic [TV_W-1:0] ntok;
  logic [`MP_BEAT_W-1:0] sd;
  logic [1:0] part;
  logic [IDX_W-1:0] idx;
  logic [$clog2(DEPTH+1)-1:0] seg_count;

  asp_fifo #(
      .WIDTH(SEG_W),
      .DEPTH(DEPTH)
  ) u_segs (
      .clk,
      .rst_n,
      .push_valid(sg_valid),
      .push_ready(sg_ready),
      .push_data ({sg_kind, sg_beats, sg_np, sg_ntok}),
      .pop_valid (hv),
      .pop_ready (hready),
      .pop_data  (head),
      .count     (seg_count)
  );

  logic rst_ni;  // registered reset of the vendored spill register (docs/library.md)
  asp_rst_bridge u_rst (
      .clk,
      .rst_n,
      .rst_ni
  );

  spill_register #(
      .T     (logic [`MP_BEAT_W-1:0]),  // one response beat
      .Bypass(1'b0)
  ) u_rsp (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(rsp_valid),
      .ready_o(rsp_ready),
      .data_i (rsp_data),
      .valid_o(sv),
      .ready_i(sready),
      .data_o (sd)
  );

  assign {kind, beats, np, ntok} = head;
  assign cpl = rsp_valid && rsp_ready && rsp_last;

  // where the beat at cnt_q of the head segment goes, and as what
  always_comb begin
    to_c = 1'b0;
    to_k = 1'b0;
    to_v = 1'b0;
    part = P_PLANE;
    idx  = IDX_W'(cnt_q);
    case (kind)
      K_CENT: to_c = 1'b1;
      K_RAW, K_HDR: begin
        if (cnt_q == '0) begin
          to_v = 1'b1;
          part = P_META;
        end else if (kind == K_HDR || cnt_q <= LEN_W'(HALF)) begin
          to_k = 1'b1;
          part = (kind == K_HDR) ? P_META : P_RAW;
          idx  = IDX_W'(cnt_q - LEN_W'(1));
        end else begin
          to_v = 1'b1;
          part = P_RAW;
          idx  = IDX_W'(cnt_q - LEN_W'(HALF + 1));
        end
      end
      K_KEY:  to_k = 1'b1;
      K_VAL:  to_v = 1'b1;
      default: begin  // the end segment: a marker on v, no beat
        to_v = 1'b1;
        part = P_END;
      end
    endcase
  end

  assign c_valid = hv && sv && to_c;
  assign k_valid = hv && sv && to_k;
  assign v_valid = hv && (sv || part == P_END) && to_v;
  assign take = (c_valid && c_ready) || (k_valid && k_ready) || (v_valid && v_ready);
  assign sready = hv && take && part != P_END;
  assign hready = take && (part == P_END || cnt_q == beats - LEN_W'(1));

  always_comb begin
    cnt_d = cnt_q;
    if (take) cnt_d = hready ? '0 : cnt_q + LEN_W'(1);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else cnt_q <= cnt_d;
  end

  assign c_data = sd;
  assign k_data = sd;
  assign v_data = (part == P_END) ? '0 : sd;  // the end marker carries no beat
  assign k_kind = part;
  assign v_kind = part;
  assign k_idx  = idx;
  assign v_idx  = idx;
  assign k_np   = np;
  assign v_np   = np;
  assign k_ntok = ntok;
  assign v_ntok = ntok;

  logic unused;
  assign unused = &{1'b0, seg_count};

endmodule : spa_route
