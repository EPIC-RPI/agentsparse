// Module:     spa_check
// Function:   Decides whether a frame's descriptor is inside the unit's domain (contract
//             section 5, amendment 2026-11-23): no_query when g = 0, reject for any
//             other refusal (the conditions are listed in the walkthrough).
// Golden:     model/op_spa.py::frame_check
// Latency:    1 cycle: the region ends are registered; reject and no_query follow a
//             descriptor that has been stable for one cycle
// Interfaces: frame [static]: desc, beats, img_bytes, dense_call;
//             verdict [level]: reject, no_query
// Parameters: D, T, G_MAX, N_CAND_MAX, KF_MIN, BEAT_W, BEAT_BYTES, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"
`include "params.svh"

module spa_check #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned T = `T,  // tokens per page
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame at most
    parameter int unsigned BEAT_CNT_W = 16,  // bits of the frame's input beat count
    parameter int unsigned MAX_TIERS = 4  // tier entries of the descriptor
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic [    2*`MP_BEAT_W-1:0] desc,
    input  logic [      BEAT_CNT_W-1:0] beats,
    input  logic [`OP_OPND_BYTES_W-1:0] img_bytes,
    input  logic                        dense_call,
    output logic                        reject,
    output logic                        no_query
);

  localparam int unsigned BYTE_W = 8, WORD_W = 32, N_W = 16;  // descriptor field widths
  localparam int unsigned N_REG = 6;  // regions: cent, hdr, key, val, sink, tail
  localparam int unsigned END_W = WORD_W + 2;  // a base plus an offset below 2^29
  localparam int unsigned BB = `MP_BEAT_BYTES;  // bytes per beat (base alignment)
  localparam int unsigned HDR_STRIDE = ((2 * T + 2 * D + BB - 1) / BB) * BB;  // 288
  localparam int unsigned PAGE_PLANES = T * D;  // bytes of a page's four planes (2048)
  localparam int unsigned RAW_STRIDE = ((2 * T + 2 * T * D + BB - 1) / BB) * BB;  // 4128
  localparam int unsigned PF_B = 24, NC_B = 26, NTAIL_B = 28, KF_B = 32, G_B = 33;  // bytes
  localparam int unsigned FL_B = 34, NT_B = 35, TIER_B = 36, TIER_BYTES = 4;  // bytes
  localparam int unsigned F_SINK = 1;  // flag bit of the sink (spa_frame.F_SINK)
  localparam int unsigned Q_BEATS_PER_G = D * BYTE_W / `MP_BEAT_W;  // query beats per query
  localparam int unsigned DESC_BEATS = 2;  // descriptor beats
  localparam int unsigned MAX_BITS = 8;  // the widest read of a tier
  localparam int unsigned TP_W = N_W + 1 - $clog2(T);  // bits of a tail page count
  localparam int unsigned R_CENT = 0, R_HDR = 1, R_KEY = 2, R_VAL = 3, R_SINK = 4;  // regions
  localparam int unsigned R_TAIL = 5;  // (the descriptor's base order)

  logic [N_W:0] top;  // page_first + n_cand: one past the last candidate page
  logic [TP_W-1:0] tail_pages;  // ceil(n_tail / T)
  logic [N_REG*END_W-1:0] end_d, end_q;  // where each region's reads end
  logic [N_REG-1:0] used_d, used_q;  // the regions this frame may read
  logic bad_d, bad_q, ranked, dense, tier_bad, past;
  logic [BYTE_W-1:0] g, n_tiers, kb, vb;
  logic signed [BYTE_W-1:0] kf;
  logic [N_W-1:0] n_cand, n_tail, tier0_n;

  // x times a constant by shifts and adds (the constants have one or two bits set)
  function automatic logic [END_W-1:0] cmul(input logic [END_W-1:0] x, input int unsigned c);
    cmul = '0;
    for (int unsigned b = 0; b < END_W; b++) if (((c >> b) & 1) != 0) cmul = cmul + (x << b);
  endfunction

  function automatic logic bits_ok(input logic [7:0] b);  // 2, 4, 6 or 8 bits
    bits_ok = (b[0] == 1'b0) && (b != '0) && (b <= 8'(MAX_BITS));
  endfunction

  function automatic logic [END_W-1:0] base(input int unsigned i);  // region base i
    base = END_W'(desc[i*WORD_W+:WORD_W]);
  endfunction

  assign g          = desc[G_B*BYTE_W+:BYTE_W];
  assign n_tiers    = desc[NT_B*BYTE_W+:BYTE_W];
  assign kf         = desc[KF_B*BYTE_W+:BYTE_W];
  assign n_cand     = desc[NC_B*BYTE_W+:N_W];
  assign n_tail     = desc[NTAIL_B*BYTE_W+:N_W];
  assign tier0_n    = desc[(TIER_B+2)*BYTE_W+:N_W];
  assign dense      = desc[FL_B*BYTE_W] || dense_call;
  assign ranked     = !dense && (n_cand > tier0_n);
  assign top        = (N_W + 1)'(desc[PF_B*BYTE_W+:N_W]) + (N_W + 1)'(n_cand);
  assign tail_pages = TP_W'(((N_W + 1)'(n_tail) + (N_W + 1)'(T - 1)) >> $clog2(T));

  always_comb begin
    tier_bad = 1'b0;
    for (int unsigned i = 0; i < MAX_TIERS; i++) begin
      kb = desc[(TIER_B+TIER_BYTES*i)*BYTE_W+:BYTE_W];
      vb = desc[(TIER_B+TIER_BYTES*i+1)*BYTE_W+:BYTE_W];
      if (BYTE_W'(i) < n_tiers && !(bits_ok(kb) && bits_ok(vb))) tier_bad = 1'b1;
    end
    bad_d = g > BYTE_W'(G_MAX) || n_tiers == '0 || n_tiers > BYTE_W'(MAX_TIERS) || tier_bad
        || kf < $signed(BYTE_W'(`KF_MIN)) || (ranked && n_cand > N_W'(`N_CAND_MAX)) ||
        beats < BEAT_CNT_W'(DESC_BEATS) + BEAT_CNT_W'(Q_BEATS_PER_G) * BEAT_CNT_W'(g);
    for (int unsigned i = 0; i < N_REG; i++)
    if (desc[i*WORD_W+:$clog2(BB)] != '0) bad_d = 1'b1;  // a base off a beat
    end_d[R_CENT*END_W+:END_W] = base(R_CENT) + cmul(END_W'(top), D);
    end_d[R_HDR*END_W+:END_W] = base(R_HDR) + cmul(END_W'(top), HDR_STRIDE);
    end_d[R_KEY*END_W+:END_W] = base(R_KEY) + cmul(END_W'(top), PAGE_PLANES);
    end_d[R_VAL*END_W+:END_W] = base(R_VAL) + cmul(END_W'(top), PAGE_PLANES);
    end_d[R_SINK*END_W+:END_W] = base(R_SINK) + END_W'(RAW_STRIDE);
    end_d[R_TAIL*END_W+:END_W] = base(R_TAIL) + cmul(END_W'(tail_pages), RAW_STRIDE);
    used_d[R_CENT] = ranked;
    used_d[R_HDR] = n_cand != '0;
    used_d[R_KEY] = n_cand != '0;
    used_d[R_VAL] = n_cand != '0;
    used_d[R_SINK] = desc[FL_B*BYTE_W+F_SINK];
    used_d[R_TAIL] = n_tail != '0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      end_q  <= '0;
      used_q <= '0;
      bad_q  <= 1'b0;
    end else begin
      end_q  <= end_d;
      used_q <= used_d;
      bad_q  <= bad_d;
    end
  end

  always_comb begin
    past = 1'b0;
    for (int unsigned i = 0; i < N_REG; i++)
    if (used_q[i] && end_q[i*END_W+:END_W] > END_W'(img_bytes)) past = 1'b1;
  end
  assign reject   = bad_q || past;
  assign no_query = (g == '0);

endmodule : spa_check
