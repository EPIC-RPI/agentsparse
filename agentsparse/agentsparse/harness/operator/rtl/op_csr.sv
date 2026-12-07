// Module:     op_csr
// Function:   AXI-Lite registers of the operator shell (map in model/csr.py): the call
//             configuration (unit, frames, frame bytes, cfg_user, output region, operand
//             table), START, and the status, result, counter and checksum read-back.
// Golden:     model/csr.py::RegisterFile
// Latency:    a write takes effect 1 cycle after both AW and W are accepted; a read
//             returns 1 cycle after AR is accepted
// Interfaces: s_* (AXI-Lite slave: one transaction per channel at a time, OKAY
//             responses, full-word writes); start (pulse), unit_sel, frames, frame_bytes,
//             cfg_user, out_base, out_bytes, opnd_base, opnd_bytes (configuration out);
//             status, calls, result, counters, active, checksum (read-back in)
// Parameters: ADDR_W, CFG_W, FRAMES_W, CALLS_W, STATUS_W, N_OPND, OPND_BYTES_W,
//             MAX_OPND, OP_N_COUNTERS, CNT_W, CSUM_W, SEL_W, BEAT_BYTES, MAX_BURST, TAG_W,
//             AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"
`include "op_params.svh"

module op_csr #(
    parameter int unsigned N_UNITS = 1  // units behind the unit select
) (
    input logic clk,
    input logic rst_n,

    input  logic                       s_awvalid,
    output logic                       s_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input  logic                       s_wvalid,
    output logic                       s_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] s_wstrb,
    output logic                       s_bvalid,
    input  logic                       s_bready,
    output logic [ `MP_AXI_RESP_W-1:0] s_bresp,
    input  logic                       s_arvalid,
    output logic                       s_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic                       s_rvalid,
    input  logic                       s_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s_rresp,

    output logic                                     start,
    output logic [                    `MP_SEL_W-1:0] unit_sel,
    output logic [                 `OP_FRAMES_W-1:0] frames,
    output logic [             `OP_OPND_BYTES_W-1:0] frame_bytes,
    output logic [                    `MP_CFG_W-1:0] cfg_user,
    output logic [                   `MP_ADDR_W-1:0] out_base,
    output logic [             `OP_OPND_BYTES_W-1:0] out_bytes,
    output logic [      `OP_N_OPND*`MP_ADDR_W-1:0] opnd_base,
    output logic [`OP_N_OPND*`OP_OPND_BYTES_W-1:0] opnd_bytes,

    input logic [                  `OP_STATUS_W-1:0] status,
    input logic [                   `OP_CALLS_W-1:0] calls,
    input logic [                  `MP_AXIL_DATA_W-1:0] result,
    input logic [`MP_CNT_W*`OP_N_COUNTERS-1:0] counters,
    input logic [               `MP_CNT_W-1:0] active,
    input logic [                   `MP_CSUM_W-1:0] checksum
);

  localparam int unsigned DW = `MP_AXIL_DATA_W;  // register bits
  localparam int unsigned RI_W = `MP_AXIL_ADDR_W - 2;  // register word-index bits
  localparam int unsigned SLOT_W = 5;  // read-write words live at word indices 8..31
  localparam int unsigned SLOTS = 2 ** SLOT_W;
  // Word indices (byte offset / 4), mirrored from model/csr.py.
  localparam logic [RI_W-1:0] R_CTRL = 'h00, R_STATUS = 'h01, R_MAGIC = 'h02, R_GEOM = 'h03;
  localparam logic [RI_W-1:0] R_RESULT = 'h04, R_RW_FIRST = 'h08, R_RW_LAST = 'h1F;
  localparam logic [RI_W-1:0] R_CNT0 = 'h20, R_CSUM_LO = 'h48, R_CSUM_HI = 'h49;
  localparam logic [RI_W-1:0] R_ACT_LO = 'h4A, R_ACT_HI = 'h4B;  // res_active_cycles
  localparam logic [RI_W-1:0] R_CNT_END = R_CNT0 + RI_W'(2 * `OP_N_COUNTERS);  // past last
  localparam logic [SLOT_W-1:0] S_UNIT = 'h08, S_FRAMES = 'h09, S_FBYTES = 'h0A;
  localparam logic [SLOT_W-1:0] S_USER = 'h0B, S_OUT_LO = 'h0C, S_OUT_HI = 'h0D;
  localparam logic [SLOT_W-1:0] S_OUT_BYTES = 'h0E, S_OPND0 = 'h10;  // operand k: 4 words
  localparam int unsigned OPND_WORDS = 4;  // base low, base high, bytes, unused
  localparam logic [DW-1:0] MAGIC = 'h4F505332;  // "OPS2": OPS1 plus res_active_cycles
  localparam logic [DW-1:0] GEOM = DW'((`MP_BEAT_BYTES / 4) | ($clog2(`OP_N_OPND) << 6)
      | (`MP_MAX_BURST << 8) | (`MP_TAG_W << 16) | (N_UNITS << 20)
      | (`OP_N_COUNTERS << 24));  // model/csr.py

  if (`MP_ADDR_W != 2 * DW || `MP_CFG_W != DW || `OP_OPND_BYTES_W != DW
      || `OP_FRAMES_W != DW || `OP_N_OPND > `OP_MAX_OPND) begin : gen_check_widths
    $error("op_csr: the map assumes 64-bit addresses, 32-bit words and MAX_OPND operands");
  end

  logic aw_got_q, aw_got_d, w_got_q, w_got_d, bvalid_q, bvalid_d, rvalid_q, rvalid_d;
  logic [RI_W-1:0] awaddr_q, awaddr_d, raddr, cnt_word;
  logic [DW-1:0] wdata_q, wdata_d, rdata_q, rdata_d, rd_word;
  logic [SLOTS-1:0][DW-1:0] regs_q, regs_d;  // read-write words by slot (packed: one reset)
  logic start_q, start_d, do_write;

  assign s_awready = !aw_got_q;
  assign s_wready  = !w_got_q;
  assign s_bvalid  = bvalid_q;
  assign s_bresp   = '0;
  assign s_arready = !rvalid_q || s_rready;
  assign s_rvalid  = rvalid_q;
  assign s_rdata   = rdata_q;
  assign s_rresp   = '0;
  assign do_write  = aw_got_q && w_got_q && (!bvalid_q || s_bready);
  assign raddr     = s_araddr[`MP_AXIL_ADDR_W-1:2];
  assign cnt_word  = raddr - R_CNT0;

  always_comb begin
    aw_got_d = (aw_got_q || s_awvalid) && !do_write;
    w_got_d  = (w_got_q || s_wvalid) && !do_write;
    awaddr_d = (s_awvalid && s_awready) ? s_awaddr[`MP_AXIL_ADDR_W-1:2] : awaddr_q;
    wdata_d  = (s_wvalid && s_wready) ? s_wdata : wdata_q;
    bvalid_d = do_write || (bvalid_q && !s_bready);
    regs_d   = regs_q;
    start_d  = 1'b0;
    if (do_write) begin
      if (awaddr_q == R_CTRL) start_d = wdata_q[0];
      else if (awaddr_q >= R_RW_FIRST && awaddr_q <= R_RW_LAST)
        regs_d[awaddr_q[SLOT_W-1:0]] = wdata_q;
    end
  end

  always_comb begin
    rd_word = '0;
    if (raddr == R_STATUS) rd_word = DW'(status) | (DW'(calls) << (DW / 2));
    else if (raddr == R_MAGIC) rd_word = MAGIC;
    else if (raddr == R_GEOM) rd_word = GEOM;
    else if (raddr == R_RESULT) rd_word = result;
    else if (raddr >= R_RW_FIRST && raddr <= R_RW_LAST) rd_word = regs_q[raddr[SLOT_W-1:0]];
    else if (raddr >= R_CNT0 && raddr < R_CNT_END) rd_word = counters[DW*int'(cnt_word)+:DW];
    else if (raddr == R_CSUM_LO) rd_word = checksum[DW-1:0];
    else if (raddr == R_CSUM_HI) rd_word = checksum[`MP_CSUM_W-1:DW];
    else if (raddr == R_ACT_LO) rd_word = active[DW-1:0];
    else if (raddr == R_ACT_HI) rd_word = active[`MP_CNT_W-1:DW];
    rvalid_d = (s_arvalid && s_arready) || (rvalid_q && !s_rready);
    rdata_d  = (s_arvalid && s_arready) ? rd_word : rdata_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      aw_got_q <= 1'b0;
      w_got_q  <= 1'b0;
      bvalid_q <= 1'b0;
      rvalid_q <= 1'b0;
      awaddr_q <= '0;
      wdata_q  <= '0;
      rdata_q  <= '0;
      regs_q   <= '0;
      start_q  <= 1'b0;
    end else begin
      aw_got_q <= aw_got_d;
      w_got_q  <= w_got_d;
      bvalid_q <= bvalid_d;
      rvalid_q <= rvalid_d;
      awaddr_q <= awaddr_d;
      wdata_q  <= wdata_d;
      rdata_q  <= rdata_d;
      regs_q   <= regs_d;
      start_q  <= start_d;
    end
  end

  assign start       = start_q;
  assign unit_sel    = regs_q[S_UNIT][`MP_SEL_W-1:0];
  assign frames      = regs_q[S_FRAMES];
  assign frame_bytes = regs_q[S_FBYTES];
  assign cfg_user    = regs_q[S_USER];
  assign out_base    = {regs_q[S_OUT_HI], regs_q[S_OUT_LO]};
  assign out_bytes   = regs_q[S_OUT_BYTES];
  always_comb begin
    for (int unsigned k = 0; k < `OP_N_OPND; k++) begin
      opnd_base[`MP_ADDR_W*k+:`MP_ADDR_W] = {regs_q[S_OPND0+SLOT_W'(OPND_WORDS*k+1)],
                                             regs_q[S_OPND0+SLOT_W'(OPND_WORDS*k)]};
      opnd_bytes[DW*k+:DW] = regs_q[S_OPND0+SLOT_W'(OPND_WORDS*k+2)];
    end
  end

  logic unused;
  assign unused = &{1'b0, s_wstrb, s_araddr[1:0], s_awaddr[1:0]};

endmodule : op_csr
