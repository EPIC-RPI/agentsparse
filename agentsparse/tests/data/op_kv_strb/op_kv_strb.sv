// Module:     op_kv_strb
// Function:   Test unit of the operator shell's write port with byte strobes (a decode
//             step's token into part of a beat). A frame is two beats: a descriptor
//             (bit 0 read, bit 1 masked, [63:32] beat index i, [68:64] beats n, 1..16,
//             [127:96] the byte enables of a masked append) and a data beat. An append
//             writes the data beat at beat i of the resident image (operand 1), every
//             byte, or with "masked" only the bytes whose enable is set; the unit waits
//             until the write is acknowledged and returns the beat. A read sums beats
//             i..i+n-1 lane by lane (32-bit, wrapping) and returns them.
// Golden:     tests/data/op_kv_strb/kv_strb_model.py::golden
// Latency:    per frame: 2 input beats, the write (to its B) or the read, 1 output beat
// Interfaces: the operator slot (start, done, cfg_*, in, req/rsp, out);
//             wr [stream]: wr_valid, wr_ready, wr_addr, wr_beats; wd [stream]: wr_dvalid,
//             wr_dready, wr_data, wr_dstrb, wr_dlast; wr_pending [level]
// Parameters: ADDR_W, BEAT_W, BEAT_BYTES, BEATS_W, TAG_W, OUT_W, FRAMES_W, N_OPND
`include "mp_params.svh"
`include "op_params.svh"
`include "op_wr_params.svh"

module op_kv_strb (
    input logic clk,
    input logic rst_n,

    input  logic                                   start,
    output logic                                   done,
    input  logic [                  `MP_CFG_W-1:0] cfg_user,
    input  logic [               `OP_FRAMES_W-1:0] cfg_frames,
    input  logic [      `OP_N_OPND*`MP_ADDR_W-1:0] cfg_opnd_base,
    input  logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] cfg_opnd_bytes,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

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

    output logic                      wr_valid,
    input  logic                      wr_ready,
    output logic [    `MP_ADDR_W-1:0] wr_addr,
    output logic [   `MP_BEATS_W-1:0] wr_beats,
    output logic                      wr_dvalid,
    input  logic                      wr_dready,
    output logic [    `MP_BEAT_W-1:0] wr_data,
    output logic [`MP_BEAT_BYTES-1:0] wr_dstrb,
    output logic                      wr_dlast,
    input  logic [ `OP_WR_PEND_W-1:0] wr_pending,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  typedef enum logic [2:0] {
    IDLE,
    DESC,
    DATA,
    WREQ,
    WDAT,
    WWAIT,
    RREQ,
    OUT
  } state_e;
  localparam int unsigned LANES = `MP_BEAT_W / 32;

  state_e state_q, state_d;
  logic [`OP_FRAMES_W-1:0] left_q, left_d;
  logic done_q, done_d, op_q, op_d;
  logic [`MP_ADDR_W-1:0] addr_q, addr_d;
  logic [`MP_BEATS_W-1:0] n_q, n_d;
  logic [`MP_BEAT_W-1:0] acc_q, acc_d;
  logic [`MP_BEAT_BYTES-1:0] strb_q, strb_d;

  assign in_ready  = (state_q == DESC) || (state_q == DATA);
  assign wr_valid  = (state_q == WREQ);
  assign wr_addr   = addr_q;
  assign wr_beats  = `MP_BEATS_W'(1);
  assign wr_dvalid = (state_q == WDAT);
  assign wr_data   = acc_q;
  assign wr_dstrb  = strb_q;
  assign wr_dlast  = 1'b1;
  assign req_valid = (state_q == RREQ);
  assign req_addr  = addr_q;
  assign req_beats = n_q;
  assign req_tag   = '0;
  assign rsp_ready = 1'b1;
  assign out_valid = (state_q == OUT);
  assign out_data  = acc_q;
  assign out_last  = 1'b1;
  assign done      = done_q;

  always_comb begin
    state_d = state_q;
    left_d  = left_q;
    done_d  = 1'b0;
    op_d    = op_q;
    addr_d  = addr_q;
    n_d     = n_q;
    acc_d   = acc_q;
    strb_d  = strb_q;
    if (rsp_valid) begin  // read beats summed lane by lane, whatever the state
      for (int unsigned l = 0; l < LANES; l++)
      acc_d[32*l+:32] = acc_q[32*l+:32] + rsp_data[32*l+:32];
    end
    unique case (state_q)
      IDLE:
      if (start) begin
        left_d  = cfg_frames;
        state_d = (cfg_frames == '0) ? IDLE : DESC;
        done_d  = (cfg_frames == '0);
      end
      DESC:
      if (in_valid) begin
        op_d = in_data[0];
        addr_d = cfg_opnd_base[`MP_ADDR_W+:`MP_ADDR_W] +
            (`MP_ADDR_W'(in_data[63:32]) << $clog2(`MP_BEAT_BYTES));
        n_d = in_data[64+:`MP_BEATS_W];
        strb_d = in_data[1] ? in_data[96+:`MP_BEAT_BYTES] : '1;
        state_d = DATA;
      end
      DATA:
      if (in_valid) begin
        acc_d   = op_q ? '0 : in_data;
        state_d = op_q ? RREQ : WREQ;
      end
      WREQ: if (wr_ready) state_d = WDAT;
      WDAT: if (wr_dready) state_d = WWAIT;
      WWAIT: if (wr_pending == '0) state_d = OUT;
      RREQ: if (req_ready) state_d = WWAIT;  // reused: wait for the response below
      OUT:
      if (out_ready) begin
        left_d  = left_q - `OP_FRAMES_W'(1);
        state_d = (left_q == `OP_FRAMES_W'(1)) ? IDLE : DESC;
        done_d  = (left_q == `OP_FRAMES_W'(1));
      end
      default: state_d = IDLE;
    endcase
    if (state_q == WWAIT && op_q) state_d = (rsp_valid && rsp_last) ? OUT : WWAIT;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      left_q  <= '0;
      done_q  <= 1'b0;
      op_q    <= 1'b0;
      addr_q  <= '0;
      n_q     <= '0;
      acc_q   <= '0;
      strb_q  <= '0;
    end else begin
      state_q <= state_d;
      left_q  <= left_d;
      done_q  <= done_d;
      op_q    <= op_d;
      addr_q  <= addr_d;
      n_q     <= n_d;
      acc_q   <= acc_d;
      strb_q  <= strb_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, cfg_user, cfg_opnd_base[0+:`MP_ADDR_W],
                    cfg_opnd_base[`OP_N_OPND*`MP_ADDR_W-1:2*`MP_ADDR_W], cfg_opnd_bytes,
                    in_last, in_data[`MP_BEAT_W-1:96+`MP_BEAT_BYTES], in_data[95:69],
                    in_data[31:2], rsp_tag};

endmodule : op_kv_strb
