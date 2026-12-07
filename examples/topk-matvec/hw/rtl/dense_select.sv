// Module:     dense_select
// Function:   Baseline selector: reads the vector once and emits every (index, value) in
//             ascending index order, so the unit reads every weight column. Same ports as
//             topk_select, so the two are interchangeable in topk_matvec.
// Golden:     model/topk_matvec.py::dense_select
// Latency:    N_IN + 1 cycles from start to done; the last element is emitted in the
//             done cycle
// Interfaces: start (pulse, accepted when busy is low), busy, done (pulse);
//             activation read port act_rd_en / act_rd_addr -> act_rd_data one cycle later;
//             sel (sel_en, sel_idx, sel_x), no handshake: one element per cycle
// Parameters: N_IN, ACT_W, IDX_W

`include "params.svh"

module dense_select (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     start,
    output logic                     busy,
    output logic                     done,
    output logic                     act_rd_en,
    output logic        [`IDX_W-1:0] act_rd_addr,
    input  logic signed [`ACT_W-1:0] act_rd_data,
    output logic                     sel_en,
    output logic        [`IDX_W-1:0] sel_idx,
    output logic signed [`ACT_W-1:0] sel_x
);

  typedef enum logic [1:0] {
    S_IDLE,  // waiting for start
    S_EMIT,  // read x[addr], emit it one cycle later
    S_ELAST  // the last element is on act_rd_data; done
  } state_t;

  state_t state_d, state_q;
  logic [`IDX_W-1:0] addr_d, addr_q;  // activation address issued this cycle
  logic [`IDX_W-1:0] idx_d, idx_q;  // index of the element now on act_rd_data
  logic emit_d, emit_q;  // act_rd_data holds an element
  logic last_addr;

  always_comb begin
    last_addr = addr_q == `IDX_W'(`N_IN - 1);
    state_d   = state_q;
    addr_d    = addr_q;
    act_rd_en = state_q == S_EMIT;
    done      = state_q == S_ELAST;
    if (act_rd_en) addr_d = last_addr ? '0 : addr_q + 1'b1;
    case (state_q)
      S_IDLE:  if (start) state_d = S_EMIT;
      S_EMIT:  if (last_addr) state_d = S_ELAST;
      S_ELAST: state_d = S_IDLE;
      default: state_d = S_IDLE;
    endcase
    emit_d = act_rd_en;
    idx_d  = addr_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      addr_q  <= '0;
      idx_q   <= '0;
      emit_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      addr_q  <= addr_d;
      idx_q   <= idx_d;
      emit_q  <= emit_d;
    end
  end

  assign busy        = state_q != S_IDLE;
  assign act_rd_addr = addr_q;
  assign sel_en      = emit_q;
  assign sel_idx     = idx_q;
  assign sel_x       = act_rd_data;

endmodule
