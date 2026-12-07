// Module:     mp_index_gather
// Function:   Example memory-path unit: fetches the blocks named by a host-written index
//             list (side table, one index per word) and forwards them in list order. A
//             block is 2**cfg_user[3:0] beats at cfg_base + index * block bytes; with
//             cfg_user[4] set, an index equal to its predecessor + 1 joins its request.
// Golden:     model/index_gather.py::run
// Latency:    first request 5 cycles after start (table read, capture, two address
//             stages, run);
//             a response beat leaves combinationally (OUT_BEATS > 1: packed, +1 cycle)
// Interfaces: job [req/resp]: start, done (pulses);
//             config [static]: cfg_base (page aligned), cfg_len (indices), cfg_user (block
//               size, coalesce) (stable from start to done);
//             side table [memory]: tbl_addr -> tbl_data (one cycle later);
//             req [stream]: req_* (requests out, tag 0);
//             rsp [stream]: rsp_* (responses in);
//             out [stream]: out_* (output)
// Parameters: BEAT_W, BEAT_BYTES, MAX_BURST, BEATS_W, TAG_W, ADDR_W, LEN_W, CFG_W,
//             TBL_AW, TBL_DW, PAGE_BEATS, LOG2B_W, OUT_W
`include "mp_params.svh"

module mp_index_gather (
    input logic clk,
    input logic rst_n,

    input  logic                  start,
    output logic                  done,
    input  logic [`MP_ADDR_W-1:0] cfg_base,
    input  logic [ `MP_LEN_W-1:0] cfg_len,
    input  logic [ `MP_CFG_W-1:0] cfg_user,

    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,
    input  logic [ `MP_TAG_W-1:0] rsp_tag,
    input  logic                  rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  localparam int unsigned COALESCE_BIT = `MP_LOG2B_W;  // cfg_user bit enabling coalescing

  typedef enum logic {
    IDLE,
    RUN
  } state_e;

  state_e state_q, state_d;
  logic [`MP_LEN_W-1:0] popped_q, popped_d;  // indices taken into requests
  logic [`MP_LEN_W-1:0] sent_q, sent_d;  // beats forwarded
  logic run_v_q, run_v_d;  // a request is being assembled
  logic [`MP_ADDR_W-1:0] run_addr_q, run_addr_d;  // its address
  logic [`MP_BEATS_W-1:0] run_beats_q, run_beats_d;  // its length so far
  logic [`MP_TBL_DW-1:0] run_next_q, run_next_d;  // the index that would extend it
  logic done_q, done_d;
  logic [`MP_LOG2B_W-1:0] log2b;  // log2 of the block size in beats
  logic [  `MP_BEATS_W:0] block;  // block size in beats
  logic coalesce, head_v, head_pstart, pop, extend, exhausted, req_fire, out_fire;
  logic beat_fire, beat_last;
  logic [`MP_ADDR_W-1:0] head_addr;
  logic [`MP_TBL_DW-1:0] head_idx;

  assign log2b = cfg_user[`MP_LOG2B_W-1:0];
  assign coalesce = cfg_user[COALESCE_BIT];
  assign block = (`MP_BEATS_W + 1)'(1) << log2b;

  mp_index_prefetch u_prefetch (
      .clk,
      .rst_n,
      .start(start && state_q == IDLE),
      .cfg_base,
      .cfg_len,
      .log2b,
      .tbl_addr,
      .tbl_data,
      .ent_valid(head_v),
      .ent_ready(pop),
      .ent_pstart(head_pstart),
      .ent_addr(head_addr),
      .ent_idx(head_idx)
  );

  // Assemble requests: a head that cannot join the current run ends it.
  assign exhausted = (popped_q == cfg_len);
  assign extend = coalesce && run_v_q && head_v && (head_idx == run_next_q) && !head_pstart
      && ({1'b0, run_beats_q} + block <= (`MP_BEATS_W + 1)'(`MP_MAX_BURST));
  assign req_valid = run_v_q && ((head_v && !extend) || exhausted);
  assign req_fire = req_valid && req_ready;
  assign pop = head_v && (!run_v_q || extend || req_fire);
  assign req_addr = run_addr_q;
  assign req_beats = run_beats_q;
  assign req_tag = '0;

  // Read beats leave in list order, packed OUT_BEATS to an output beat (a wire at 1).
  assign beat_last = (sent_q == (cfg_len << log2b) - `MP_LEN_W'(1));
  assign beat_fire = rsp_valid && rsp_ready;
  assign out_fire = out_valid && out_ready;
  assign done = done_q;

  asp_width #(
      .IN_W (`MP_BEAT_W),
      .OUT_W(`MP_OUT_W)
  ) u_width (
      .clk,
      .rst_n,
      .in_valid(rsp_valid),
      .in_ready(rsp_ready),
      .in_data (rsp_data),
      .in_last (beat_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

  always_comb begin
    state_d = state_q;
    popped_d = pop ? popped_q + `MP_LEN_W'(1) : popped_q;
    sent_d = beat_fire ? sent_q + `MP_LEN_W'(1) : sent_q;
    run_v_d = run_v_q;
    run_addr_d = run_addr_q;
    run_beats_d = run_beats_q;
    run_next_d = run_next_q;
    done_d = 1'b0;
    if (pop && extend) begin
      run_beats_d = run_beats_q + `MP_BEATS_W'(block);
      run_next_d  = run_next_q + `MP_TBL_DW'(1);
    end else if (pop) begin
      run_v_d = 1'b1;
      run_addr_d = head_addr;
      run_beats_d = `MP_BEATS_W'(block);
      run_next_d = head_idx + `MP_TBL_DW'(1);
    end else if (req_fire) begin
      run_v_d = 1'b0;
    end
    if (state_q == IDLE && start) begin
      popped_d = '0;
      sent_d   = '0;
      run_v_d  = 1'b0;
      state_d  = (cfg_len == '0) ? IDLE : RUN;
      done_d   = (cfg_len == '0);
    end else if (state_q == RUN && out_fire && out_last) begin
      state_d = IDLE;
      done_d  = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      popped_q <= '0;
      sent_q <= '0;
      run_v_q <= 1'b0;
      run_addr_q <= '0;
      run_beats_q <= '0;
      run_next_q <= '0;
      done_q <= 1'b0;
    end else begin
      state_q <= state_d;
      popped_q <= popped_d;
      sent_q <= sent_d;
      run_v_q <= run_v_d;
      run_addr_q <= run_addr_d;
      run_beats_q <= run_beats_d;
      run_next_q <= run_next_d;
      done_q <= done_d;
    end
  end

  // Interface signals this unit does not use.
  logic unused;
  assign unused = &{1'b0, cfg_user[`MP_CFG_W-1:COALESCE_BIT+1], rsp_tag, rsp_last};

endmodule : mp_index_gather
