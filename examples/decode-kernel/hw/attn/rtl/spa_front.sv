// Module:     spa_front
// Function:   The front register: loads a call's frames one at a time (the descriptor,
//             then the query beats for spa_qbuf) when spa_frames allows (load_ok), decodes
//             and checks the descriptor (spa_check), holds the frame until job_free, and
//             pulses done once every frame is loaded and the engine is idle. A refused
//             frame runs as an empty one; g = 0 starts no job (walkthrough).
// Golden:     model/op_spa.py::front_fields
// Latency:    1 cycle per input beat; job_start 3 cycles after the frame's last beat (one
//             cycle forms q_sum, one checks the descriptor); the next frame's first beat 2
//             cycles after job_free with load_ok; done 1 cycle after idle (2 after the last output beat) once every frame
//             is loaded (cfg_frames = 0: 1 cycle after start)
// Interfaces: call [req/resp]: start, done, cfg_frames, cfg_user (cfg_user[0] DENSE),
//             cfg_img_bytes;
//             in [stream]: in_valid, in_ready, in_data, in_last;
//             job [req/resp]: job_start, job_free;
//             stages [level]: job_held, load_ok, idle;
//             frame [level]: job_base, job_page_first, job_n_cand, job_n_tail, job_kappa,
//             job_kf, job_g, job_dense, job_sink, job_levels, job_signmag, job_ranked,
//             job_np_k, job_np_v, job_tier_n, job_qen;
//             q [valid-only]: q_valid, q_slot, q_data (the query beats, to spa_qbuf)
// Parameters: D, G_MAX, BEAT_W, BEAT_BYTES, FRAMES_W, CFG_W, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"
`include "params.svh"

module spa_front #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame at most
    parameter int unsigned BYTE_W = 8,  // a descriptor byte, a query element
    parameter int unsigned WORD_W = 32,  // a descriptor base (u32)
    parameter int unsigned N_W = 16,  // a descriptor count (u16)
    parameter int unsigned NP_W = 3,  // planes read, 1..4
    parameter int unsigned N_BASES = 6,  // region bases of the descriptor
    parameter int unsigned MAX_TIERS = 4  // tier entries of the descriptor
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        start,
    output logic                        done,
    input  logic [    `OP_FRAMES_W-1:0] cfg_frames,
    input  logic [       `MP_CFG_W-1:0] cfg_user,
    input  logic [`OP_OPND_BYTES_W-1:0] cfg_img_bytes, // bytes of the KV image (operand 1)

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic job_start,
    output logic job_held,  // the register holds a checked frame (job_start .. job_free)
    input logic job_free,
    input logic load_ok,  // the next frame may be loaded (spa_frames)
    input logic idle,  // no frame left in the engine (spa_frames)
    output logic [N_BASES*WORD_W-1:0] job_base,  // cent, hdr, key, val, sink, tail
    output logic [N_W-1:0] job_page_first,
    output logic [N_W-1:0] job_n_cand,
    output logic [N_W-1:0] job_n_tail,
    output logic [N_W-1:0] job_kappa,
    output logic signed [BYTE_W-1:0] job_kf,
    output logic [$clog2(G_MAX+1)-1:0] job_g,
    output logic job_dense,
    output logic job_sink,
    output logic job_levels,
    output logic job_signmag,
    output logic job_ranked,
    output logic [MAX_TIERS*NP_W-1:0] job_np_k,  // per tier: key planes (kb / 2)
    output logic [MAX_TIERS*NP_W-1:0] job_np_v,  // per tier: value planes
    output logic [MAX_TIERS*N_W-1:0] job_tier_n,  // per tier: pages (0 past n_tiers)
    output logic [G_MAX-1:0] job_qen,  // the queries below g
    output logic q_valid,  // a query beat
    output logic [$clog2(G_MAX*D*BYTE_W/`MP_BEAT_W)-1:0] q_slot,
    output logic [`MP_BEAT_W-1:0] q_data
);

  localparam int unsigned DESC_W = 2 * `MP_BEAT_W;  // the 64-byte descriptor
  localparam int unsigned Q_BEATS = G_MAX * D * BYTE_W / `MP_BEAT_W;  // query beats kept
  localparam int unsigned BEAT_CNT_W = 16;  // beats of a frame counted (more are ignored)
  localparam int unsigned G_W = $clog2(G_MAX + 1);  // bits of job_g
  localparam int unsigned TIER_B = 36;  // descriptor byte of tier 0 (4 bytes per tier)
  localparam int unsigned FL_B = 34, NT_B = 35, G_B = 33, KF_B = 32;  // byte offsets
  localparam int unsigned PF_B = 24, NC_B = 26, NTAIL_B = 28, KQ_B = 30;  // byte offsets
  localparam int unsigned TIER_BYTES = 4;  // kb u8, vb u8, n u16
  localparam int unsigned FLAG_BITS = 4;  // dense, sink, levels, signmag
  localparam int unsigned F_SINK = 1, F_LEVELS = 2, F_SIGNMAG = 3;  // flag bits (spa_frame)

  typedef enum logic [2:0] {
    IDLE,
    WAIT,
    LOAD,
    SUM,
    CHECK,
    FULL,
    LAST
  } state_e;

  state_e state_q, state_d;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;
  logic [BEAT_CNT_W-1:0] beat_q, beat_d, nbeat_q, nbeat_d;  // beat index; beats of the frame
  logic [DESC_W-1:0] desc_q, desc_d;
  logic [G_MAX-1:0] qen_q, qen_d;  // the queries below g (from the descriptor's g byte)
  logic dense_q, dense_d, start_q, start_d, done_q, done_d, fire, rej_q, rej_d, reject, no_q;
  logic q_we, rdy_q, rdy_d;
  logic [BYTE_W-1:0] g_raw, n_tiers;

  assign in_ready = rdy_q;  // state_q == LOAD, from its own flip-flop (the shell's port timing)
  assign fire     = in_valid && in_ready;

  always_comb begin
    state_d = state_q;
    left_d  = left_q;
    beat_d  = beat_q;
    desc_d  = desc_q;
    qen_d   = qen_q;
    dense_d = dense_q;
    nbeat_d = nbeat_q;
    rej_d   = rej_q;
    start_d = 1'b0;
    done_d  = 1'b0;
    unique case (state_q)
      IDLE:
      if (start) begin
        {left_d, dense_d, beat_d} = {cfg_frames, cfg_user[0], BEAT_CNT_W'(0)};
        state_d = (cfg_frames == '0) ? IDLE : WAIT;
        done_d = (cfg_frames == '0);
      end
      WAIT: if (load_ok) state_d = LOAD;
      LOAD:  // in_ready is high in LOAD alone (rdy_q, from state_d == LOAD)
      if (fire) begin
        // beat 0 clears the second half: a frame of one beat decodes as g = 0, as the
        // golden's zero padding (it kept the previous frame's g before: a review)
        if (beat_q == '0) {desc_d, qen_d} = {DESC_W'(in_data), G_MAX'(0)};
        if (beat_q == BEAT_CNT_W'(1)) begin
          desc_d[`MP_BEAT_W+:`MP_BEAT_W] = in_data;
          for (int unsigned g = 0; g < G_MAX; g++) begin  // g < min(g_raw, G_MAX)
            qen_d[g] = BYTE_W'(g) < in_data[(G_B-`MP_BEAT_BYTES)*BYTE_W+:BYTE_W];
          end
        end
        if (beat_q != '1) beat_d = beat_q + BEAT_CNT_W'(1);
        if (in_last) begin
          {nbeat_d, beat_d} = {beat_d, BEAT_CNT_W'(0)};  // nbeat saturates at 2^16 - 1 beats
          state_d = SUM;
        end
      end
      SUM: state_d = CHECK;  // spa_qbuf's q_sum has taken the last beat
      CHECK:
      if (!no_q) begin  // spa_check's verdict is ready
        {rej_d, start_d} = {reject, 1'b1};
        state_d = FULL;
      end else begin  // g = 0: no job
        left_d  = left_q - `OP_FRAMES_W'(1);
        state_d = (left_q == `OP_FRAMES_W'(1)) ? LAST : WAIT;
      end
      FULL:
      if (job_free) begin
        left_d  = left_q - `OP_FRAMES_W'(1);
        state_d = (left_q == `OP_FRAMES_W'(1)) ? LAST : WAIT;
      end
      LAST:
      if (idle) begin  // every frame loaded and gone
        state_d = IDLE;
        done_d  = 1'b1;
      end
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      left_q  <= '0;
      beat_q  <= '0;
      dense_q <= 1'b0;
      nbeat_q <= '0;
      rej_q   <= 1'b0;
      start_q <= 1'b0;
      done_q  <= 1'b0;
      desc_q  <= '0;
      qen_q   <= '0;
      rdy_q   <= 1'b0;
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
      beat_q  <= beat_d;
      dense_q <= dense_d;
      nbeat_q <= nbeat_d;
      rej_q   <= rej_d;
      start_q <= start_d;
      done_q  <= done_d;
      desc_q  <= desc_d;
      qen_q   <= qen_d;
      rdy_q   <= rdy_d;
    end
  end

  // the descriptor, decoded (spa_frame.DESC_FIELDS, model/op_spa.py::front_fields)
  assign g_raw   = desc_q[G_B*BYTE_W+:BYTE_W];
  assign n_tiers = desc_q[NT_B*BYTE_W+:BYTE_W];
  assign job_g   = (g_raw > BYTE_W'(G_MAX)) ? G_W'(G_MAX) : G_W'(g_raw);
  always_comb begin
    for (int unsigned i = 0; i < MAX_TIERS; i++) begin
      job_np_k[i*NP_W+:NP_W] = desc_q[(TIER_B+TIER_BYTES*i)*BYTE_W+1+:NP_W];  // kb / 2
      job_np_v[i*NP_W+:NP_W] = desc_q[(TIER_B+TIER_BYTES*i+1)*BYTE_W+1+:NP_W];
      job_tier_n[i*N_W+:N_W] = (BYTE_W'(i) < n_tiers) ? desc_q[(TIER_B+TIER_BYTES*i+2)*BYTE_W+:N_W] : '0;
    end
  end
  assign job_base       = desc_q[0+:N_BASES*WORD_W];
  assign job_page_first = desc_q[PF_B*BYTE_W+:N_W];
  // a refused frame is an empty one: no candidates, no sink, no tail
  assign job_n_cand     = rej_q ? '0 : desc_q[NC_B*BYTE_W+:N_W];
  assign job_n_tail     = rej_q ? '0 : desc_q[NTAIL_B*BYTE_W+:N_W];
  assign job_kappa      = desc_q[KQ_B*BYTE_W+:N_W];
  assign job_kf         = desc_q[KF_B*BYTE_W+:BYTE_W];
  assign job_dense      = desc_q[FL_B*BYTE_W] || dense_q;
  assign job_sink       = desc_q[FL_B*BYTE_W+F_SINK] && !rej_q;
  assign job_levels     = desc_q[FL_B*BYTE_W+F_LEVELS];
  assign job_signmag    = desc_q[FL_B*BYTE_W+F_SIGNMAG];
  assign job_ranked     = !job_dense && (job_n_cand > job_tier_n[0+:N_W]);
  assign job_start      = start_q;
  assign job_held       = (state_q == FULL);
  assign job_qen        = qen_q;
  assign done           = done_q;

  // a query beat: beats 2 .. 1 + Q_BEATS of the frame
  assign rdy_d          = (state_d == LOAD);
  assign q_we           = fire && beat_q >= BEAT_CNT_W'(2) && beat_q < BEAT_CNT_W'(2 + Q_BEATS);

  assign q_valid        = q_we;
  assign q_slot         = $clog2(Q_BEATS)'(beat_q - BEAT_CNT_W'(2));
  assign q_data         = in_data;

  spa_check u_check (
      .clk,
      .rst_n,
      .desc      (desc_q),
      .beats     (nbeat_q),
      .img_bytes (cfg_img_bytes),
      .dense_call(dense_q),
      .reject,
      .no_query  (no_q)
  );

  logic unused;
  assign unused = &{1'b0, desc_q[DESC_W-1:(TIER_B+TIER_BYTES*MAX_TIERS)*BYTE_W],
                    desc_q[(FL_B*BYTE_W+FLAG_BITS)+:FLAG_BITS], g_raw[BYTE_W-1:G_W], cfg_user[`MP_CFG_W-1:1]};

endmodule : spa_front
