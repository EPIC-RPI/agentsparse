// Module:     l4_coll
// Function:   The linear engine's row collector: the NP lane groups' row words (S11a),
//             each port through a two-word FIFO, merged into the engine's output stream (S11) in row
//             order with padding rows dropped and last on the final real row, one run a
//             descriptor, then a done word with the run's status and real rows.
// Golden:     model/l4c.py::collect
// Latency:    3 + 1 row from a lane word to its S11 word (the input FIFO, the merge,
//             the held row, the output FIFO); one word per cycle
// Interfaces: run [stream]: r_valid, r_ready, r_void, r_code (one a RUN, from the decoder);
//             lanes [stream x NP]: l_valid, l_ready, l_data, l_last (port k at bit k
//               and at [k*OUT_W +: OUT_W]);
//             out [stream]: o_valid, o_ready, o_data, o_last (S11);
//             done [stream]: d_valid, d_ready, d_status, d_rows
// Parameters: NP, NP_W, OUT_W, ST_W, RCNT_W

`include "params.svh"

module l4_coll (
    input logic clk,
    input logic rst_n,

    input  logic             r_valid,
    output logic             r_ready,
    input  logic             r_void,
    input  logic [`ST_W-1:0] r_code,

    input  logic [       `NP-1:0] l_valid,
    output logic [       `NP-1:0] l_ready,
    input  logic [`NP*`OUT_W-1:0] l_data,
    input  logic [       `NP-1:0] l_last,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last,

    output logic               d_valid,
    input  logic               d_ready,
    output logic [  `ST_W-1:0] d_status,
    output logic [`RCNT_W-1:0] d_rows
);

  logic [`NP-1:0] s_valid, s_ready, s_last;  // the ports after their input slices
  logic [`NP*`OUT_W-1:0] s_data;
  logic rs_valid, rs_ready, rs_void;
  logic [1:0] run_count;  // $clog2(DEPTH + 1) bits at DEPTH 2
  logic [`ST_W-1:0] rs_code;
  logic m_valid, m_ready, m_fin, m_stub, m_void;
  logic [`OUT_W-1:0] m_data;
  logic [ `ST_W-1:0] m_code;
  logic c_valid, c_ready, c_last;  // S11 from l4_cout, before the output FIFO
  logic [`OUT_W-1:0] c_data;
  logic [1:0] ofifo_count;  // $clog2(DEPTH + 1) bits at DEPTH 2
  logic cd_valid, cd_ready, out_empty;  // l4_cout's done word, held until S11 has left

  // each lane input through a two-word FIFO: its push_ready is a register, so the merge's
  // NP-way select reaches no lane's ready in the same cycle (timed ports at NP = 24: the
  // slice's combinational ready missed 300 MHz)
  for (genvar k = 0; k < `NP; k++) begin : g_in
    logic [1:0] in_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
    logic unused_in_count;
    assign unused_in_count = &{1'b0, in_count};
    asp_fifo #(
        .WIDTH(`OUT_W + 1),
        .DEPTH(2)
    ) u_in (
        .clk,
        .rst_n,
        .push_valid(l_valid[k]),
        .push_ready(l_ready[k]),
        .push_data ({l_last[k], l_data[k*`OUT_W+:`OUT_W]}),
        .pop_valid (s_valid[k]),
        .pop_ready (s_ready[k]),
        .pop_data  ({s_last[k], s_data[k*`OUT_W+:`OUT_W]}),
        .count     (in_count)
    );
  end

  // the run descriptor through a two-word FIFO: the merge takes it when all NP first
  // words are there, so a register slice's ready would carry that NP-input AND to
  // r_ready (timed ports at NP = 24 missed 300 MHz on that path)
  asp_fifo #(
      .WIDTH(`ST_W + 1),
      .DEPTH(2)
  ) u_run (
      .clk,
      .rst_n,
      .push_valid(r_valid),
      .push_ready(r_ready),
      .push_data ({r_void, r_code}),
      .pop_valid (rs_valid),
      .pop_ready (rs_ready),
      .pop_data  ({rs_void, rs_code}),
      .count     (run_count)
  );

  logic unused_run;  // the descriptor FIFO's fill level is not used
  assign unused_run = &{1'b0, run_count};

  l4_cmerge u_merge (
      .clk,
      .rst_n,
      .r_valid(rs_valid),
      .r_ready(rs_ready),
      .r_void (rs_void),
      .r_code (rs_code),
      .l_valid(s_valid),
      .l_ready(s_ready),
      .l_data (s_data),
      .l_last (s_last),
      .m_valid,
      .m_ready,
      .m_data,
      .m_fin,
      .m_stub,
      .m_void,
      .m_code
  );

  l4_cout u_out (
      .clk,
      .rst_n,
      .m_valid,
      .m_ready,
      .m_data,
      .m_fin,
      .m_stub,
      .m_void,
      .m_code,
      .o_valid(c_valid),
      .o_ready(c_ready),
      .o_data (c_data),
      .o_last (c_last),
      .d_valid(cd_valid),
      .d_ready(cd_ready),
      .d_status,
      .d_rows
  );

  // the output through a two-word FIFO: its push_ready is a register, so the consumer's
  // o_ready reaches no lane's l_ready in the same cycle (timed ports: records 98a99d,
  // 0852d0 missed 300 MHz on that path)
  asp_fifo #(
      .WIDTH(`OUT_W + 1),
      .DEPTH(2)
  ) u_ofifo (
      .clk,
      .rst_n,
      .push_valid(c_valid),
      .push_ready(c_ready),
      .push_data ({c_last, c_data}),
      .pop_valid (o_valid),
      .pop_ready (o_ready),
      .pop_data  ({o_last, o_data}),
      .count     (ofifo_count)
  );

  // the done word leaves only when the run's last S11 word has left the FIFO: a token is
  // sent after every output word of its command is written (kernel contract 2.3)
  assign out_empty = ofifo_count == '0;
  assign d_valid   = cd_valid && out_empty;
  assign cd_ready  = d_ready && out_empty;

endmodule : l4_coll
