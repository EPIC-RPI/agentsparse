// Module:     op_topk_matvec
// Function:   Operator-slot unit: top-k column-select matrix-vector product. For each
//             input frame (N_IN int8 activations) it keeps the K of largest magnitude
//             (ties: lower index), reads only their weight columns from the resident
//             operand and streams y = W[:, kept] @ x[kept] (N_OUT int32) as one output
//             frame. DENSE (or K = 0, K >= N_IN) reads every column: the baseline. The
//             front (load, histogram, scan) of frame f+1 overlaps the back (selector pass,
//             fetch, accumulate, drain) of frame f through two activation-buffer slots.
// Golden:     model/tkm.py::call
// Golden-timing: model/tkm.py::call_cycles
// Latency:    see call_cycles: about N_IN + scan + 3 for the first frame's front, then
//             per frame about K * COL_BEATS + round trip + N_OUT/8 + 11 cycles
// Interfaces: start, done (pulses, one per call); cfg_user (K [15:0], DENSE [16]),
//             cfg_frames, cfg_opnd_base, cfg_opnd_bytes (operand table, entry W_OPND =
//             weights), stable from start to done; in_valid/in_ready/in_data/in_last
//             (activations, IN_ACTS per word); req_valid/req_ready/req_addr/req_beats/
//             req_tag (weight reads, tag 0); rsp_valid/rsp_ready/rsp_data/rsp_tag/
//             rsp_last (weight beats); out_valid/out_ready/out_data/out_last (results,
//             out_last on each frame's last beat)
// Parameters: N_IN, CNT_W, MAG_W, CFG_K_W, CFG_DENSE_BIT, FRAMES_W, N_OPND, W_OPND,
//             OPND_BYTES_W, IN_W, ACT_AW, ADDR_W, CFG_W, BEAT_W, BEATS_W, TAG_W, OUT_W
`include "params.svh"
`include "mp_params.svh"

module op_topk_matvec (
    input logic clk,
    input logic rst_n,

    input  logic                             start,
    output logic                             done,
    input  logic [            `MP_CFG_W-1:0] cfg_user,
    input  logic [            `FRAMES_W-1:0] cfg_frames,
    input  logic [   `N_OPND*`MP_ADDR_W-1:0] cfg_opnd_base,
    input  logic [`N_OPND*`OPND_BYTES_W-1:0] cfg_opnd_bytes,

    input  logic             in_valid,
    output logic             in_ready,
    input  logic [`IN_W-1:0] in_data,
    input  logic             in_last,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,
    input  logic                   rsp_valid,
    output logic                   rsp_ready,
    input  logic [ `MP_BEAT_W-1:0] rsp_data,
    input  logic [  `MP_TAG_W-1:0] rsp_tag,
    input  logic                   rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  logic run_q, run_d, done_q, done_d;  // a call is running; done pulse
  logic [`FRAMES_W-1:0] left_q, left_d;  // frames of the call not yet delivered
  logic [`CFG_K_W-1:0] k_field;
  logic dense, call_go, frame_done;
  logic [`CNT_W-1:0] n_cols;
  logic hf_valid, hf_ready, hf_slot, wr_en;
  logic [`MAG_W-1:0] hf_thr;
  logic [`CNT_W-1:0] hf_take;
  logic [`ACT_AW-1:0] wr_addr, rd_addr;
  logic [`IN_W-1:0] wr_data, rd_data;

  // K = 0 or K >= N_IN keeps every column: the dense path (no selector pass).
  assign k_field = cfg_user[`CFG_K_W-1:0];
  assign dense = cfg_user[`CFG_DENSE_BIT] || (k_field == '0) || (int'(k_field) >= `N_IN);
  assign n_cols = dense ? `CNT_W'(`N_IN) : `CNT_W'(k_field);
  assign call_go = start && !run_q;
  assign done = done_q;

  always_comb begin
    run_d  = run_q;
    left_d = frame_done ? left_q - 1'b1 : left_q;
    done_d = 1'b0;
    if (call_go) begin
      run_d  = (cfg_frames != '0);
      left_d = cfg_frames;
      done_d = (cfg_frames == '0);
    end else if (run_q && frame_done && left_q == `FRAMES_W'(1)) begin
      run_d  = 1'b0;
      done_d = 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q  <= 1'b0;
      left_q <= '0;
      done_q <= 1'b0;
    end else begin
      run_q  <= run_d;
      left_q <= left_d;
      done_q <= done_d;
    end
  end

  tkm_front u_front (
      .clk,
      .rst_n,
      .start(call_go),
      .frames(cfg_frames),
      .k(n_cols),
      .dense,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .wr_en,
      .wr_addr,
      .wr_data,
      .hf_valid,
      .hf_ready,
      .hf_slot,
      .hf_thr,
      .hf_take
  );

  asp_ram_sdp #(
      .AW(`ACT_AW),
      .DW(`IN_W)
  ) u_act (
      .clk,
      .wr_en,
      .wr_addr,
      .wr_data,
      .rd_addr,
      .rd_data
  );

  tkm_back u_back (
      .clk,
      .rst_n,
      .hf_valid,
      .hf_ready,
      .hf_slot,
      .hf_thr,
      .hf_take,
      .n_cols,
      .dense,
      .base(cfg_opnd_base[`W_OPND*`MP_ADDR_W+:`MP_ADDR_W]),
      .rd_addr,
      .rd_data,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .out_valid,
      .out_ready,
      .out_data,
      .out_last,
      .frame_done
  );

  // The other operand entries are the shell's: the stream (0) and spares; the weights'
  // byte count is not needed (the frame size fixes every address).
  logic unused;
  assign unused = &{1'b0, cfg_opnd_bytes, cfg_user[`MP_CFG_W-1:`CFG_DENSE_BIT+1],
                    cfg_opnd_base[`MP_ADDR_W-1:0],
                    cfg_opnd_base[`N_OPND*`MP_ADDR_W-1:(`W_OPND+1)*`MP_ADDR_W]};

endmodule : op_topk_matvec
