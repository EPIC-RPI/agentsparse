// Module:     spa_qbuf
// Function:   The queries of two frames (sets w_par and rd_par): writes each query beat
//             of the loading frame (slot k: query k / (D / 32), channels 32 (k mod (D / 32))
//             up) into set w_par of one asp_ram_sdp per query and beat of a chunk, reads
//             one chunk of LANES channels of every query of set rd_par per cycle (queries
//             past g read as zeros: rd_qen), and forms the loading frame's q_sum = sum_g q_g
//             (qen) as the beats arrive. A beat is written one cycle after it arrives, each
//             RAM (bank) from its own enable and address flip-flops.
// Golden:     model/op_spa.py::query_store
// Latency:    1 cycle from rd_addr to rd_data; a beat readable from 2 cycles after w_valid
//             (the write register); q_sum 1 cycle after the beat
// Interfaces: w [valid-only]: w_valid, w_slot, w_data;
//             mask [level]: qen, rd_qen;
//             sets [level]: w_par, rd_par;
//             rd [memory]: rd_addr -> rd_data;
//             frame [level]: q_sum
// Parameters: D, G_MAX, LANES, BEAT_W
`include "mp_params.svh"
`include "params.svh"

module spa_qbuf #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame at most
    parameter int unsigned LANES = `LANES,  // channels of a chunk read
    parameter int unsigned QS_W = 8 + $clog2(`G_MAX + 1),  // bits of one q_sum channel
    parameter int unsigned BYTE_W = 8,  // a query element
    parameter int unsigned Q_BEATS = G_MAX * D * BYTE_W / `MP_BEAT_W,  // query beats kept
    parameter int unsigned SLOT_W = $clog2(Q_BEATS),  // bits of a beat's slot
    parameter int unsigned CH_A = $clog2(D / LANES)  // bits of a chunk address
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          w_valid,
    input  logic [            SLOT_W-1:0] w_slot,
    input  logic [        `MP_BEAT_W-1:0] w_data,
    input  logic                          w_par,    // the loading frame's set
    input  logic [             G_MAX-1:0] qen,      // the loading frame's queries below g
    input  logic                          rd_par,   // the set read
    input  logic [             G_MAX-1:0] rd_qen,   // its queries below g
    input  logic [              CH_A-1:0] rd_addr,
    output logic [G_MAX*LANES*BYTE_W-1:0] rd_data,
    output logic [            D*QS_W-1:0] q_sum
);

  localparam int unsigned BW = `MP_BEAT_W;  // bits of a beat
  localparam int unsigned EB = BW / BYTE_W;  // elements of a beat
  localparam int unsigned QB = D / EB;  // beats of one query
  localparam int unsigned SUB = LANES / EB;  // beats of one chunk
  localparam int unsigned QB_W = $clog2(QB);  // bits of a beat within a query
  localparam int unsigned BANKS = G_MAX * SUB;  // RAMs, each with its own write register

  logic [G_MAX*LANES*BYTE_W-1:0] raw;
  logic [D*QS_W-1:0] qs_q, qs_d;
  logic [QB_W-1:0] b;  // the beat's position within its query
  logic [SLOT_W-QB_W-1:0] g;  // its query
  logic signed [QS_W-1:0] add;
  logic [BANKS-1:0] wen_q, wen_d;  // a bank's write, registered
  logic [BANKS*(CH_A+1)-1:0] wa_q, wa_d;  // its address (set, chunk), loaded only by its beats
  logic [BW-1:0] wd_q;  // the beat, registered

  assign b = w_slot[QB_W-1:0];
  assign g = w_slot[SLOT_W-1:QB_W];

  // the write register: bank (q, s) takes the beats of query q at beat s of a chunk; its
  // address flip-flops change only with its own beats, so the banks' addresses are
  // separate nets (on opspa5 the beat counter's bits drove all 1,184 distributed-RAM cells)
  always_comb begin
    wen_d = '0;
    wa_d  = wa_q;
    for (int unsigned q = 0; q < G_MAX; q++) begin
      for (int unsigned s = 0; s < SUB; s++) begin
        if (w_valid && int'(g) == q && int'(b) % SUB == s) begin
          wen_d[q*SUB+s] = 1'b1;
          wa_d[(q*SUB+s)*(CH_A+1)+:CH_A+1] = {w_par, CH_A'(int'(b) / SUB)};
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) wen_q <= '0;
    else wen_q <= wen_d;
  end

  always_ff @(posedge clk) begin  // address and data: no reset (written only under wen_q)
    wa_q <= wa_d;
    wd_q <= w_data;
  end

  // one RAM per query and beat of a chunk: word c holds the query's chunk c
  for (genvar q = 0; q < G_MAX; q++) begin : gen_q
    for (genvar s = 0; s < SUB; s++) begin : gen_s
      asp_ram_sdp #(
          .AW(CH_A + 1),
          .DW(BW)
      ) u_ram (
          .clk,
          .wr_en  (wen_q[q*SUB+s]),
          .wr_addr(wa_q[(q*SUB+s)*(CH_A+1)+:CH_A+1]),
          .wr_data(wd_q),
          .rd_addr({rd_par, rd_addr}),
          .rd_data(raw[(q*LANES+s*EB)*BYTE_W+:BW])
      );
    end
  end

  // q_sum: the beat's 32 channels, query 0's beat first (it starts the sum), the queries
  // past g left out
  always_comb begin
    qs_d = qs_q;
    add  = '0;
    if (w_valid) begin
      for (int unsigned k = 0; k < QB; k++) begin
        if (b == QB_W'(k)) begin
          for (int unsigned e = 0; e < EB; e++) begin
            add = qen[g] ? QS_W'($signed(w_data[e*BYTE_W+:BYTE_W])) : '0;
            qs_d[(k*EB+e)*QS_W+:QS_W] = (g == '0) ? add : qs_q[(k*EB+e)*QS_W+:QS_W] + add;
          end
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) qs_q <= '0;
    else qs_q <= qs_d;
  end

  // the chunk read, the queries past g as zeros (rd_qen is static while a frame is read)
  always_comb begin
    for (int unsigned q = 0; q < G_MAX; q++) begin
      rd_data[q*LANES*BYTE_W+:LANES*BYTE_W] = rd_qen[q] ? raw[q*LANES*BYTE_W+:LANES*BYTE_W] : '0;
    end
  end

  assign q_sum = qs_q;

  if (LANES % EB != 0 || D % LANES != 0) begin : gen_check
    $error("spa_qbuf: LANES must be a multiple of a beat's elements and divide D");
  end

endmodule : spa_qbuf
