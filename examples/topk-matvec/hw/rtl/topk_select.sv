// Module:     topk_select
// Function:   Selects the K largest-magnitude activations of one vector without sorting.
//             Pass 1 reads the vector and fills the magnitude histogram; the scan finds
//             the threshold T and take; pass 2 reads the vector again and emits every
//             kept (index, value) in ascending index order. Ties go to the lower index.
// Golden:     model/topk_matvec.py::topk_select
// Latency:    2*N_IN + (MAX_MAG - T) + 4 cycles from start to done; the last selection
//             is emitted in the done cycle
// Interfaces: start (pulse, accepted when busy is low), busy, done (pulse);
//             activation read port act_rd_en / act_rd_addr -> act_rd_data one cycle later;
//             sel (sel_en, sel_idx, sel_x), no handshake: one selection per cycle at most
// Parameters: N_IN, ACT_W, MAG_W, CNT_W, IDX_W

`include "params.svh"

module topk_select (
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

  typedef enum logic [2:0] {
    S_IDLE,   // waiting for start
    S_HIST,   // pass 1: read x[addr], count its magnitude one cycle later
    S_HLAST,  // the last magnitude of pass 1 is counted; start the scan
    S_SCAN,   // threshold_scan walks the histogram
    S_EMIT,   // pass 2: read x[addr], keep or drop it one cycle later
    S_ELAST   // the last element of pass 2 is decided; done
  } state_t;

  state_t state_d, state_q;
  logic [`IDX_W-1:0] addr_d, addr_q;  // activation address issued this cycle
  logic [`IDX_W-1:0] idx_d, idx_q;  // index of the element now on act_rd_data
  logic count_d, count_q;  // act_rd_data holds a pass-1 element
  logic emit_d, emit_q;  // act_rd_data holds a pass-2 element
  logic hist_clear, scan_start, scan_done, filt_clear, last_addr, keep;
  logic [`MAG_W-1:0] mag, rd_bin, thr;
  logic [`CNT_W-1:0] rd_count, take;

  always_comb begin
    last_addr  = addr_q == `IDX_W'(`N_IN - 1);
    state_d    = state_q;
    addr_d     = addr_q;
    hist_clear = 1'b0;
    scan_start = 1'b0;
    filt_clear = 1'b0;
    act_rd_en  = state_q == S_HIST || state_q == S_EMIT;
    done       = state_q == S_ELAST;
    if (act_rd_en) addr_d = last_addr ? '0 : addr_q + 1'b1;
    case (state_q)
      S_IDLE:  if (start) {hist_clear, state_d} = {1'b1, S_HIST};
      S_HIST:  if (last_addr) state_d = S_HLAST;
      S_HLAST: {scan_start, state_d} = {1'b1, S_SCAN};
      S_SCAN:  if (scan_done) {filt_clear, state_d} = {1'b1, S_EMIT};
      S_EMIT:  if (last_addr) state_d = S_ELAST;
      S_ELAST: state_d = S_IDLE;
      default: state_d = S_IDLE;
    endcase
    count_d = state_q == S_HIST;
    emit_d  = state_q == S_EMIT;
    idx_d   = addr_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      addr_q  <= '0;
      idx_q   <= '0;
      count_q <= 1'b0;
      emit_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      addr_q  <= addr_d;
      idx_q   <= idx_d;
      count_q <= count_d;
      emit_q  <= emit_d;
    end
  end

  abs_mag u_abs_mag (
      .value(act_rd_data),
      .mag  (mag)
  );

  mag_histogram u_hist (
      .clk     (clk),
      .rst_n   (rst_n),
      .clear   (hist_clear),
      .in_valid(count_q),
      .in_mag  (mag),
      .rd_bin  (rd_bin),
      .rd_count(rd_count)
  );

  threshold_scan u_scan (
      .clk     (clk),
      .rst_n   (rst_n),
      .start   (scan_start),
      .rd_bin  (rd_bin),
      .rd_count(rd_count),
      .done    (scan_done),
      .thr     (thr),
      .take    (take)
  );

  select_filter u_filter (
      .clk     (clk),
      .rst_n   (rst_n),
      .clear   (filt_clear),
      .thr     (thr),
      .take    (take),
      .in_valid(emit_q),
      .in_mag  (mag),
      .keep    (keep)
  );

  assign busy        = state_q != S_IDLE;
  assign act_rd_addr = addr_q;
  assign sel_en      = keep;
  assign sel_idx     = idx_q;
  assign sel_x       = act_rd_data;

endmodule
