// Module:     l4_cmd
// Function:   The linear engine's command decoder (kernel contract 2.3, 3.2 S1/S2, 3.9):
//             one command at a time, one token a command. LOADX passes exactly one
//             activation frame to the lane groups (l4_xgate) and answers its check
//             (l4_xchk); RUN sets the run's layer and rows, offers the run's descriptor and
//             answers the collector's done word; END answers the call's command count and
//             first status (l4_calls); another opcode answers 7.
// Golden:     model/l4c.py::decode
// Latency:    1 cycle from a command to its first action; a token one cycle after its
//             command ends (LOADX: the frame's last taken; RUN: the done word taken)
// Interfaces: cmd [stream]: c_valid, c_ready, c_data (S1);
//             token [stream]: t_valid, t_ready, t_data (S2);
//             x in [stream]: x_valid, x_ready, x_data, x_last (S8 from d_quant);
//             x out [stream]: xg_valid, xg_ready, xg_data, xg_last (to the groups: the
//               LOADX's frame, or one stub word for a RUN with no vector);
//             config [static]: cfg_layer, cfg_rows, cfg_rows_en (the RUN's, held until
//               the next RUN);
//             run [stream]: r_valid, r_ready, r_void, r_code (to l4_lin);
//             done [stream]: d_valid, d_ready, d_status, d_rows (from l4_lin)
// Parameters: TOK_W, BEAT_W, LAYER_W, ROWS_W, ST_W, RCNT_W, N_W, CALL_W, D_IN_MAX, LANES

`include "params.svh"

module l4_cmd #(
    parameter int unsigned BEAT_W  = `BEAT_W,   // activation word bits
    parameter int unsigned LAYER_W = `LAYER_W,  // layer bits
    parameter int unsigned ROWS_W  = `ROWS_W,   // rows a port bits
    parameter int unsigned ST_W    = `ST_W,     // status bits
    parameter int unsigned RCNT_W  = `RCNT_W    // real rows bits
) (
    input logic clk,
    input logic rst_n,

    input  logic              c_valid,
    output logic              c_ready,
    input  logic [`TOK_W-1:0] c_data,

    output logic              t_valid,
    input  logic              t_ready,
    output logic [`TOK_W-1:0] t_data,

    input  logic              x_valid,
    output logic              x_ready,
    input  logic [BEAT_W-1:0] x_data,
    input  logic              x_last,

    output logic              xg_valid,
    input  logic              xg_ready,
    output logic [BEAT_W-1:0] xg_data,
    output logic              xg_last,

    output logic [LAYER_W-1:0] cfg_layer,
    output logic [ ROWS_W-1:0] cfg_rows,
    output logic               cfg_rows_en,

    output logic            r_valid,
    input  logic            r_ready,
    output logic            r_void,
    output logic [ST_W-1:0] r_code,

    input  logic              d_valid,
    output logic              d_ready,
    input  logic [  ST_W-1:0] d_status,
    input  logic [RCNT_W-1:0] d_rows
);

  // S1 (contract 3.2): [7:0] opcode, [15:8] phase, [23:16] layer, [31:24] flags,
  // [95:64] arg0, [127:96] arg1; S2: [63:0] value, [71:64] unit, [79:72] status,
  // [87:80] phase, [95:88] layer
  localparam int unsigned OP_W = 8;
  localparam int unsigned VAL_W = 64;  // S2 value bits
  localparam int unsigned ARG0_LSB = 64;
  localparam int unsigned ARG1_LSB = 96;
  localparam int unsigned ARG_W = 32;
  localparam int unsigned VOID_BIT = 28;  // flags bit 4
  localparam int unsigned LANE_SH = $clog2(`LANES);  // a vector length is a multiple of 64
  localparam logic [OP_W-1:0] OP_LOADX = 8'h01;
  localparam logic [OP_W-1:0] OP_RUN = 8'h02;
  localparam logic [OP_W-1:0] OP_END = 8'hFF;
  localparam logic [OP_W-1:0] UNIT = 8'd5;  // lin4 (contract 2.3)
  localparam logic [OP_W-1:0] PH_END = 8'd15;
  localparam logic [ST_W-1:0] ST_CMD = ST_W'(7);  // a command the unit refuses
  localparam logic [ST_W-1:0] ST_FRM = ST_W'(8);  // a bad frame or no valid vector

  typedef enum logic [2:0] {
    IDLE,
    LOAD,
    XSTUB,
    ISSUE,
    WAITD,
    TOKEN
  } state_e;
  state_e state_d, state_q, after_take;

  logic is_idle, is_load, is_xstub, is_issue, is_waitd, is_token;
  logic take, x_end, r_take, d_take, t_take, c_void, is_run, is_loadx, is_endc, run_take;
  logic bad_len, bad_rows, w_take, f_end, f_bad, load_end;
  logic loaded_q;  // the groups hold a valid vector: a LOADX that answered 0, not void
  logic have_x_q;  // the groups hold a vector (a LOADX's frame), valid or not
  logic void_q, end_q, loaded_d, rows_en_q;
  logic [OP_W-1:0] op, ph_q, ly_q, ph_d, ly_d;
  logic [ARG_W-1:0] arg0, arg1;
  logic [`N_W-1:0] n_q;
  logic [LAYER_W-1:0] layer_q;
  logic [ROWS_W-1:0] rows_q;
  logic [ST_W-1:0] code_d, code_q, st_q, st_take, st_load, call_first;
  logic [VAL_W-1:0] val_q, val_take;
  logic [`CALL_W-1:0] call_count;

  assign is_idle = state_q == IDLE;
  assign is_load = state_q == LOAD;
  assign is_xstub = state_q == XSTUB;
  assign is_issue = state_q == ISSUE;
  assign is_waitd = state_q == WAITD;
  assign is_token = state_q == TOKEN;

  assign op = c_data[OP_W-1:0];
  assign arg0 = c_data[ARG0_LSB+:ARG_W];
  assign arg1 = c_data[ARG1_LSB+:ARG_W];
  assign c_void = c_data[VOID_BIT];
  assign is_loadx = op == OP_LOADX;
  assign is_run = op == OP_RUN;
  assign is_endc = op == OP_END;
  // LOADX arg0: the vector's length; RUN arg1: the rows a port carries
  assign bad_len = (arg0 == '0) || (arg0[LANE_SH-1:0] != '0) || (arg0 > ARG_W'(`D_IN_MAX));
  assign bad_rows = (arg1 == '0) || (arg1[ARG_W-1:ROWS_W] != '0);

  assign c_ready = is_idle;
  assign take = c_valid && c_ready;
  assign run_take = take && is_run;

  // the command's code, fixed when it is taken: LOADX 7 for a length lin4 does not take;
  // RUN 7 for a row count out of range, else 8 with no valid vector
  always_comb begin
    code_d = '0;
    if (is_loadx && bad_len) code_d = ST_CMD;
    else if (is_run && bad_rows) code_d = ST_CMD;
    else if (is_run && !loaded_q) code_d = ST_FRM;
  end

  // LOADX: exactly one frame through; RUN with no vector held: one stub word to the groups
  l4_xgate u_gate (
      .pass(is_load),
      .stub(is_xstub),
      .x_valid,
      .x_ready,
      .x_data,
      .x_last,
      .xg_valid,
      .xg_ready,
      .xg_data,
      .xg_last,
      .w_take,
      .f_end
  );

  l4_xchk u_chk (
      .clk,
      .rst_n,
      .w_valid(w_take),
      .w_data (x_data),
      .w_last (x_last),
      .n_exp  (n_q),
      .bad    (f_bad)
  );

  assign load_end = is_load && f_end;
  assign x_end = is_xstub && f_end;
  // a LOADX's status once its frame is read: 0 when void, its code, 8 for a bad frame
  always_comb begin
    st_load = '0;
    if (void_q) st_load = '0;
    else if (code_q != '0) st_load = code_q;
    else if (f_bad) st_load = ST_FRM;
  end
  assign loaded_d = (st_load == '0) && !void_q;

  assign r_valid  = is_issue;
  assign r_void   = void_q;
  assign r_code   = code_q;
  assign r_take   = r_valid && r_ready;
  assign d_ready  = is_waitd;
  assign d_take   = d_valid && d_ready;

  assign t_valid  = is_token;
  assign t_take   = t_valid && t_ready;
  assign t_data   = `TOK_W'({ly_q, ph_q, st_q, UNIT, val_q});

  // END's token is the call's: its commands and its first nonzero status
  l4_calls u_calls (
      .clk,
      .rst_n,
      .tok_valid (t_take),
      .tok_end   (end_q),
      .tok_status(st_q),
      .count     (call_count),
      .first     (call_first)
  );

  assign ph_d = is_endc ? PH_END : c_data[OP_W+:OP_W];
  assign ly_d = is_endc ? '0 : c_data[2*OP_W+:OP_W];
  assign val_take = is_endc ? VAL_W'(call_count) : '0;
  always_comb begin
    st_take = ST_CMD;  // an opcode lin4 does not have
    if (is_endc) st_take = call_first;
    else if (is_loadx || is_run) st_take = '0;
  end
  assign cfg_layer = layer_q;
  assign cfg_rows = rows_q;
  assign cfg_rows_en = rows_en_q;

  always_comb begin
    after_take = TOKEN;  // END and an opcode lin4 does not have answer at once
    if (is_loadx) after_take = LOAD;
    else if (is_run) after_take = have_x_q ? ISSUE : XSTUB;
  end

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      IDLE: if (take) state_d = after_take;
      LOAD: if (load_end) state_d = TOKEN;
      XSTUB: if (x_end) state_d = ISSUE;
      ISSUE: if (r_take) state_d = WAITD;
      WAITD: if (d_take) state_d = TOKEN;
      TOKEN: if (t_take) state_d = IDLE;
      default: state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= IDLE;
    else state_q <= state_d;
  end

  // the vector's state: held after a LOADX's frame (have_x_q), valid when that LOADX
  // answered 0 and was not void (loaded_q); a later LOADX replaces it; one RUN uses it;
  // invalid after reset; END does not touch it
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      loaded_q <= 1'b0;
      have_x_q <= 1'b0;
    end else if (load_end) begin
      loaded_q <= loaded_d;
      have_x_q <= 1'b1;
    end else if (run_take) begin
      loaded_q <= 1'b0;
      have_x_q <= 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (take) begin
      void_q <= c_void;
      end_q  <= is_endc;
      code_q <= code_d;
      ph_q   <= ph_d;
      ly_q   <= ly_d;
      n_q    <= arg0;
      val_q  <= val_take;
      st_q   <= st_take;
    end else if (load_end) begin
      st_q <= st_load;
    end else if (d_take) begin
      val_q <= VAL_W'(d_rows);
      st_q  <= d_status;
    end
    if (run_take) begin
      layer_q   <= c_data[2*OP_W+:LAYER_W];
      rows_q    <= arg1[ROWS_W-1:0];
      rows_en_q <= 1'b1;
    end
  end

endmodule : l4_cmd
