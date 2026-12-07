// Module:     mc_refresh
// Function:   All-bank refresh: every REFI cycles it stops the scheduler, closes every
//             open bank with one PREA once each may close, then issues REF once every
//             bank is closed with RP and RC elapsed and the previous REF's RFC is over.
// Golden:     model/refresh.py::refresh_trace
// Latency:    1 cycle (state changes take effect from the next cycle)
// Interfaces: bank_open, bank_pre_ok, bank_act_ok (one bit per bank), ref_ok (channel
//             RFC; levels) -> busy (blocks the scheduler), cmd_valid, cmd_ref (1: REF,
//             0: PREA)
// Parameters: NB, T_REFI, REFI_W, REFRESH_EN
//
// Design follows Ramulator 2.1's all-bank refresh manager (controller/refresh/impl/
// all_bank.cpp: a REF request every nREFI, served with priority, all-bank scope per
// pseudo-channel for HBM) and the U280's deployed choice of all-bank refresh
// (EN_SBREF=false, REF_CMD_PERIOD 3510 clocks).
`include "mc_params.svh"

module mc_refresh (
    input logic clk,
    input logic rst_n,

    input logic [`MC_NB-1:0] bank_open,
    input logic [`MC_NB-1:0] bank_pre_ok,
    input logic [`MC_NB-1:0] bank_act_ok,
    input logic              ref_ok,

    output logic busy,
    output logic cmd_valid,
    output logic cmd_ref
);

  typedef enum logic [1:0] {
    IDLE,   // waiting for the next interval
    CLOSE,  // closing the open banks (PREA)
    WAIT    // banks closed: waiting for RP / RC / RFC, then REF
  } state_e;

  state_e state_q, state_d;
  logic [`MC_REFI_W-1:0] left_q, left_d;  // cycles to the next refresh interval
  logic due;
  logic any_open, all_pre_ok, all_act_ok;

  assign any_open   = |bank_open;
  assign all_pre_ok = &(~bank_open | bank_pre_ok);  // every open bank may close
  assign all_act_ok = &bank_act_ok;  // every bank closed, RP and RC elapsed

  always_comb begin
    due    = `MC_REFRESH_EN && (left_q == '0);
    left_d = (left_q == '0) ? `MC_REFI_W'(`MC_T_REFI - 1) : left_q - `MC_REFI_W'(1);
  end

  always_comb begin
    state_d   = state_q;
    cmd_valid = 1'b0;
    cmd_ref   = 1'b0;
    unique case (state_q)
      IDLE: if (due) state_d = CLOSE;
      CLOSE: begin
        if (!any_open) state_d = WAIT;
        else if (all_pre_ok) begin
          cmd_valid = 1'b1;  // PREA
          state_d   = WAIT;
        end
      end
      WAIT: begin
        if (all_act_ok && ref_ok) begin
          cmd_valid = 1'b1;
          cmd_ref   = 1'b1;
          state_d   = IDLE;
        end
      end
      default: state_d = IDLE;
    endcase
  end

  assign busy = (state_q != IDLE);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      left_q  <= `MC_REFI_W'(`MC_T_REFI - 1);
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
    end
  end

endmodule : mc_refresh
