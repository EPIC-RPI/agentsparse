// Module:     spa_sched
// Function:   Issues the fetch commands of two sources on the one port: the back frame's
//             (spa_pfetch: sink, pages, tail, end) and the front frame's centroid chunks
//             (spa_cfetch). A centroid chunk goes when no back-frame command waits, or
//             when CENT_EVERY back-frame commands went since the last one (CENT_EVERY = 0:
//             centroid chunks first); a command offered and not yet taken keeps its turn.
//             Each command is one command to asp_burst_cut (requests of at most MAX_BURST
//             beats, never across 4 KiB, at most MAX_OUT outstanding; the end segment has
//             none) and one segment descriptor (kind, beats, planes, valid tokens) in its
//             output register in the same cycle.
// Golden:     model/op_spa.py::issue_pick
// Latency:    1 cycle per command plus the cut (one request per cycle while fewer than
//             MAX_OUT are outstanding)
// Interfaces: p [stream]: p_valid, p_ready, p_kind, p_addr, p_beats, p_np, p_ntok;
//             c [stream]: c_valid, c_ready, c_addr, c_beats;
//             req [stream]: req_valid, req_ready, req_addr, req_beats;
//             cpl [pulse]: cpl;
//             seg [stream]: seg_valid, seg_ready, seg_kind, seg_beats, seg_np, seg_ntok
// Parameters: T, MAX_OUT, CENT_EVERY, ADDR_W, BEATS_W, BEAT_BYTES, PAGE_BYTES, MAX_BURST
`include "mp_params.svh"
`include "params.svh"

module spa_sched #(
    parameter int unsigned T = `T,  // tokens per page
    parameter int unsigned MAX_OUT = `MAX_OUT,  // requests outstanding at most
    parameter int unsigned EVERY = `CENT_EVERY,  // back-frame commands per centroid chunk
    parameter int unsigned N_W = 16,  // bits of a descriptor count
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned LEN_W = N_W + 2,  // bits of a fetch's beats (n_cand x D / 32)
    parameter int unsigned TV_W = $clog2(`T + 1)  // bits of a valid-token count
) (
    input logic clk,
    input logic rst_n,

    input  logic                  p_valid,
    output logic                  p_ready,
    input  logic [           2:0] p_kind,
    input  logic [`MP_ADDR_W-1:0] p_addr,
    input  logic [     LEN_W-1:0] p_beats,
    input  logic [      NP_W-1:0] p_np,
    input  logic [      TV_W-1:0] p_ntok,

    input  logic                  c_valid,
    output logic                  c_ready,
    input  logic [`MP_ADDR_W-1:0] c_addr,
    input  logic [     LEN_W-1:0] c_beats,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    input  logic                   cpl,

    output logic             seg_valid,
    input  logic             seg_ready,
    output logic [      2:0] seg_kind,
    output logic [LEN_W-1:0] seg_beats,
    output logic [ NP_W-1:0] seg_np,
    output logic [ TV_W-1:0] seg_ntok
);

  localparam int unsigned BB = `MP_BEAT_BYTES;  // bytes per beat
  localparam int unsigned KIND_W = 3;  // bits of a segment kind
  localparam logic [2:0] K_CENT = 3'd0, K_END = 3'(5);  // segment kinds (spa_route)
  localparam logic [NP_W-1:0] NP_FULL = NP_W'(4);  // a centroid chunk: planes unused
  localparam int unsigned TURN_W = $clog2(EVERY + 2);  // bits of the turn count (1 at least)

  logic [TURN_W-1:0] turn_q, turn_d;  // back-frame commands since the last centroid chunk
  logic lock_q, lock_d, lsel_q, lsel_d;  // a command offered, not taken; its source
  logic pick_c, want, issue, cmd_valid, cmd_ready, cut_idle, sv_q, sv_d;
  logic [2:0] nk;
  logic [`MP_ADDR_W-1:0] na;
  logic [LEN_W-1:0] nb;
  logic [NP_W-1:0] nn;
  logic [TV_W-1:0] nt;
  logic [KIND_W+LEN_W+NP_W+TV_W-1:0] sg_q, sg_d;  // the segment register: kind, beats, np, ntok

  // the source: a centroid chunk when nothing of the back frame waits or its turn came
  assign pick_c = lock_q ? lsel_q : (c_valid && (!p_valid || turn_q == TURN_W'(EVERY)));  // it saturates at EVERY
  assign want = pick_c ? c_valid : p_valid;
  always_comb begin
    {nk, na, nb, nn, nt} = {p_kind, p_addr, p_beats, p_np, p_ntok};
    if (pick_c) {nk, na, nb, nn, nt} = {K_CENT, c_addr, c_beats, NP_FULL, TV_W'(T)};
  end

  // a command is issued when the segment register is free and the cutter takes it (the end
  // segment has no command); the register then offers the segment
  assign cmd_valid = want && !sv_q && nk != K_END;
  assign issue = want && !sv_q && (nk == K_END || cmd_ready);
  assign c_ready = issue && pick_c;
  assign p_ready = issue && !pick_c;

  always_comb begin
    sv_d   = sv_q && !seg_ready;
    sg_d   = sg_q;
    turn_d = turn_q;
    lock_d = cmd_valid && !cmd_ready;  // the cutter is still busy with the last command
    lsel_d = pick_c;
    if (issue) begin
      {sv_d, sg_d} = {1'b1, nk, nb, nn, nt};
      if (pick_c) turn_d = '0;
      else if (turn_q != TURN_W'(EVERY)) turn_d = turn_q + TURN_W'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      turn_q <= TURN_W'(EVERY);
      lock_q <= 1'b0;
      lsel_q <= 1'b0;
      sv_q   <= 1'b0;
      sg_q   <= '0;
    end else begin
      turn_q <= turn_d;
      lock_q <= lock_d;
      lsel_q <= lsel_d;
      sv_q   <= sv_d;
      sg_q   <= sg_d;
    end
  end

  asp_burst_cut #(
      .ADDR_W    (`MP_ADDR_W),
      .LEN_W     (LEN_W),
      .BEAT_BYTES(BB),
      .PAGE_BYTES(`MP_PAGE_BYTES),
      .MAX_BURST (`MP_MAX_BURST),
      .MAX_OUT   (MAX_OUT)
  ) u_cut (
      .clk,
      .rst_n,
      .cmd_valid,
      .cmd_ready,
      .cmd_addr (na),
      .cmd_beats(nb),
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .cpl,
      .idle     (cut_idle)
  );

  assign seg_valid = sv_q;
  assign {seg_kind, seg_beats, seg_np, seg_ntok} = sg_q;

  logic unused;
  assign unused = &{1'b0, cut_idle};

endmodule : spa_sched
