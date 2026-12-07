// Module:     tkm_select
// Function:   Second pass over one frame in the activation buffer, in index order: keeps
//             an element whose magnitude is above T, and one equal to T while fewer than
//             take such elements were kept (ties go to the lower index), so exactly K are
//             kept; dense keeps every element. Each kept (index, x) is pushed to the
//             selection FIFO; the pass waits while the FIFO is full (kept or not).
// Golden:     model/tkm.py::select_pass
// Golden-timing: model/tkm.py::select_cycles
// Latency:    element i is decided 3 + i cycles after go when the FIFO never fills (two
//             cycles to read the first word into cur_q while the second is fetched);
//             done pulses with element N_IN - 1
// Interfaces: go (pulse; slot, thr, take, dense stable until done or stop); stop (pulse:
//             end the pass now, the frame needs no more elements); activation buffer
//             read port rd_addr -> rd_data (one cycle); sel_valid/sel_ready/sel_idx/sel_x
//             (kept elements out, to a FIFO); done (pulse)
// Parameters: N_IN, IN_W, IN_ACTS, ACT_W, MAG_W, CNT_W, IDX_W, ACT_AW
`include "params.svh"

module tkm_select (
    input logic clk,
    input logic rst_n,

    input logic              go,
    input logic              stop,
    input logic              slot,
    input logic [`MAG_W-1:0] thr,
    input logic [`CNT_W-1:0] take,
    input logic              dense,

    output logic [`ACT_AW-1:0] rd_addr,
    input  logic [  `IN_W-1:0] rd_data,

    output logic                     sel_valid,
    input  logic                     sel_ready,
    output logic        [`IDX_W-1:0] sel_idx,
    output logic signed [`ACT_W-1:0] sel_x,
    output logic                     done
);

  localparam int unsigned WORD_AW = `ACT_AW - 1;  // word index bits inside a slot
  localparam int unsigned LANE_W = $clog2(`IN_ACTS);  // activation-in-word bits

  typedef enum logic [1:0] {
    S_IDLE,  // waiting for go
    S_READ,  // the buffer reads the frame's first word
    S_LOAD,  // word 0 enters cur_q; the buffer reads word 1
    S_RUN    // one element decided per cycle (unless the FIFO is full)
  } state_e;

  state_e state_q, state_d;
  logic [`IDX_W-1:0] idx_q, idx_d;  // element decided this cycle
  logic [WORD_AW-1:0] word_q, word_d;  // its buffer word
  logic [LANE_W-1:0] lane_q, lane_d;  // its activation in the word
  logic [`CNT_W-1:0] rem_q, rem_d;  // elements equal to T still to keep (take - kept)
  logic [`IN_W-1:0] cur_q, cur_d;  // the word being decided, shifted down one element
                                   // per step (rd_data holds the next word)
  logic [`MAG_W-1:0] mag;
  logic run, keep, tie_kept, adv, lane_last, last;

  assign run = (state_q == S_RUN);
  // The current element is always the low bits of cur_q (no lane multiplexer), the tie
  // budget is a count down (no comparison with take), and the pass advances on the FIFO's
  // registered room alone: the keep decision drives no enable (300 MHz with margin).
  assign sel_x = cur_q[`ACT_W-1:0];
  assign mag = sel_x[`ACT_W-1] ? `MAG_W'(-sel_x) : `MAG_W'(sel_x);  // |x|
  assign tie_kept = (mag == thr) && (rem_q != '0);
  assign keep = dense || (mag > thr) || tie_kept;
  assign sel_valid = run && keep;
  assign sel_idx = idx_q;
  assign adv = run && sel_ready;  // this element is done with
  assign lane_last = (lane_q == LANE_W'(`IN_ACTS - 1));
  assign last = (idx_q == `IDX_W'(`N_IN - 1));
  assign done = adv && last;
  // The buffer always reads the word after cur_q's, so it is waiting on rd_data when
  // cur_q's last element leaves. rd_addr depends on registers only: no path from the
  // buffer's output through the keep decision back to its address (300 MHz).
  assign rd_addr = {slot, (state_q == S_READ) ? word_q : word_q + 1'b1};

  always_comb begin
    state_d = state_q;
    idx_d   = idx_q;
    word_d  = word_q;
    lane_d  = lane_q;
    rem_d   = rem_q;
    cur_d   = cur_q;
    if (adv) begin
      idx_d  = idx_q + 1'b1;
      lane_d = lane_q + 1'b1;
      cur_d  = cur_q >> `ACT_W;
      if (lane_last) begin
        word_d = word_q + 1'b1;
        cur_d  = rd_data;
      end
      if (tie_kept && !dense) rem_d = rem_q - 1'b1;
      if (last) state_d = S_IDLE;
    end
    if (state_q == S_READ) begin
      state_d = S_LOAD;
      rem_d   = take;  // take is the hand-off's from the cycle after go
    end
    if (state_q == S_LOAD) begin
      state_d = S_RUN;
      cur_d   = rd_data;
    end
    if (stop) state_d = S_IDLE;
    if (go) begin
      state_d = S_READ;
      idx_d   = '0;
      word_d  = '0;
      lane_d  = '0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      idx_q   <= '0;
      word_q  <= '0;
      lane_q  <= '0;
      rem_q   <= '0;
    end else begin
      state_q <= state_d;
      idx_q   <= idx_d;
      word_q  <= word_d;
      lane_q  <= lane_d;
      rem_q   <= rem_d;
    end
  end

  always_ff @(posedge clk) begin  // datapath register: no reset needed
    cur_q <= cur_d;
  end

endmodule : tkm_select
