// Module:     mp_csr
// Function:   AXI-Lite control and status registers of the memory-path wrapper (map in
//             model/csr.py): job configuration, consumer mode, unit select, side-table
//             loading, status, counters and checksum.
// Golden:     model/csr.py::RegisterFile
// Latency:    a write takes effect 1 cycle after both AW and W are accepted; a read
//             returns 1 cycle after AR is accepted
// Interfaces: AXI-Lite AW [stream]: s_aw* (one transaction per channel at a time);
//             AXI-Lite W [stream]: s_w* (full-word writes);
//             AXI-Lite B [stream]: s_b* (OKAY responses);
//             AXI-Lite AR [stream]: s_ar*;
//             AXI-Lite R [stream]: s_r*;
//             start [pulse]: start;
//             config [static]: mode, unit_sel, cfg_base, out_base, cfg_len, cfg_user,
//               throttle (configuration out);
//             side-table write [memory]: tbl_we, tbl_waddr, tbl_wdata;
//             status [level]: status, counters, checksum (in)
// Parameters: ADDR_W, LEN_W, CFG_W, TBL_AW, TBL_DW, BEAT_BYTES, MAX_BURST, TAG_W,
//             N_COUNTERS, CNT_W, CSUM_W, PATTERN_W, SEL_W, STATUS_W, AXIL_ADDR_W,
//             AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W, OUT_BEATS
`include "mp_params.svh"

module mp_csr #(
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

    output logic                     start,
    output logic [              1:0] mode,
    output logic [    `MP_SEL_W-1:0] unit_sel,
    output logic [   `MP_ADDR_W-1:0] cfg_base,
    output logic [   `MP_ADDR_W-1:0] out_base,
    output logic [    `MP_LEN_W-1:0] cfg_len,
    output logic [    `MP_CFG_W-1:0] cfg_user,
    output logic [`MP_PATTERN_W-1:0] throttle,

    output logic                  tbl_we,
    output logic [`MP_TBL_AW-1:0] tbl_waddr,
    output logic [`MP_TBL_DW-1:0] tbl_wdata,

    input logic [`MP_STATUS_W-1:0] status,
    input logic [`MP_CNT_W*`MP_N_COUNTERS-1:0] counters,
    input logic [`MP_CSUM_W-1:0] checksum
);

  localparam int unsigned DW = `MP_AXIL_DATA_W;  // register bits
  localparam int unsigned RI_W = `MP_AXIL_ADDR_W - 2;  // register word-index bits
  localparam int unsigned SLOT_W = 4;  // read-write slots: word indices 0..15
  localparam int unsigned SLOTS = 2 ** SLOT_W;  // words 0x000..0x03C
  // Word indices (byte offset / 4), mirrored from model/csr.py.
  localparam logic [RI_W-1:0] R_CTRL = 'h00, R_STATUS = 'h01, R_MAGIC = 'h02, R_GEOM = 'h03;
  localparam logic [RI_W-1:0] R_MODE = 'h04, R_TWDATA = 'h0E, R_SCRATCH = 'h0F;
  localparam logic [RI_W-1:0] R_CNT0 = 'h10, R_CSUM_LO = 'h30, R_CSUM_HI = 'h31;
  localparam logic [RI_W-1:0] R_CNT_END = R_CNT0 + RI_W'(2 * `MP_N_COUNTERS);  // past last
  // Read-write slots (word index modulo SLOTS).
  localparam logic [SLOT_W-1:0] S_MODE = 'h4, S_UNIT = 'h5, S_BASE_LO = 'h6, S_BASE_HI = 'h7;
  localparam logic [SLOT_W-1:0] S_OUT_LO = 'h8, S_OUT_HI = 'h9, S_LEN = 'hA, S_USER = 'hB;
  localparam logic [SLOT_W-1:0] S_THR = 'hC, S_TWADDR = 'hD;
  localparam logic [DW-1:0] MAGIC = 'h4D505431;  // "MPT1"
  localparam int unsigned LOG2_OUT = $clog2(`MP_OUT_BEATS);  // GEOMETRY [7:6]
  localparam logic [DW-1:0] GEOM = DW'((`MP_BEAT_BYTES / 4) | (LOG2_OUT << 6)
      | (`MP_MAX_BURST << 8) | (`MP_TAG_W << 16) | (N_UNITS << 20)
      | (`MP_N_COUNTERS << 24));  // model/csr.py

  if (`MP_ADDR_W != 2 * DW || `MP_LEN_W != DW || `MP_CFG_W != DW || `MP_TBL_DW != DW)
  begin : gen_check_widths
    $error("mp_csr: the register map assumes 64-bit addresses and 32-bit len/user/table");
  end

  logic aw_got_q, aw_got_d, w_got_q, w_got_d, bvalid_q, bvalid_d, rvalid_q, rvalid_d;
  logic [RI_W-1:0] awaddr_q, awaddr_d, raddr;
  logic [DW-1:0] wdata_q, wdata_d, rdata_q, rdata_d, rd_word;
  logic [SLOTS-1:0][DW-1:0] regs_q, regs_d;  // read-write registers by slot (packed: one reset)
  logic start_q, start_d, tbl_we_q, tbl_we_d;
  logic [`MP_TBL_AW-1:0] tbl_waddr_q, tbl_waddr_d;
  logic do_write;
  logic [RI_W-1:0] cnt_word;  // counter word index of a read

  assign s_awready = !aw_got_q;
  assign s_wready = !w_got_q;
  assign s_bvalid = bvalid_q;
  assign s_bresp = '0;
  assign s_arready = !rvalid_q || s_rready;
  assign s_rvalid = rvalid_q;
  assign s_rdata = rdata_q;
  assign s_rresp = '0;
  assign do_write = aw_got_q && w_got_q && (!bvalid_q || s_bready);
  assign raddr = s_araddr[`MP_AXIL_ADDR_W-1:2];
  assign cnt_word = raddr - R_CNT0;

  always_comb begin
    aw_got_d = (aw_got_q || s_awvalid) && !do_write;
    w_got_d = (w_got_q || s_wvalid) && !do_write;
    awaddr_d = (s_awvalid && s_awready) ? s_awaddr[`MP_AXIL_ADDR_W-1:2] : awaddr_q;
    wdata_d = (s_wvalid && s_wready) ? s_wdata : wdata_q;
    bvalid_d = do_write || (bvalid_q && !s_bready);
    regs_d = regs_q;
    start_d = 1'b0;
    tbl_we_d = 1'b0;
    tbl_waddr_d = tbl_waddr_q;
    if (do_write) begin
      if (awaddr_q == R_CTRL) start_d = wdata_q[0];
      else if (awaddr_q == R_TWDATA) begin
        tbl_we_d = 1'b1;
        tbl_waddr_d = regs_q[S_TWADDR][`MP_TBL_AW-1:0];
        regs_d[S_TWADDR] = regs_q[S_TWADDR] + DW'(1);
      end else if (awaddr_q == R_MODE) regs_d[S_MODE] = DW'(wdata_q[1:0]);
      else if (awaddr_q > R_MODE && awaddr_q <= R_SCRATCH) regs_d[awaddr_q[SLOT_W-1:0]] = wdata_q;
    end
  end

  always_comb begin
    rd_word = '0;
    if (raddr == R_STATUS) rd_word = DW'(status);
    else if (raddr == R_MAGIC) rd_word = MAGIC;
    else if (raddr == R_GEOM) rd_word = GEOM;
    else if (raddr >= R_MODE && raddr <= R_SCRATCH && raddr != R_TWDATA)
      rd_word = regs_q[raddr[SLOT_W-1:0]];
    else if (raddr >= R_CNT0 && raddr < R_CNT_END) rd_word = counters[DW*int'(cnt_word)+:DW];
    else if (raddr == R_CSUM_LO) rd_word = checksum[DW-1:0];
    else if (raddr == R_CSUM_HI) rd_word = checksum[`MP_CSUM_W-1:DW];
    rvalid_d = (s_arvalid && s_arready) || (rvalid_q && !s_rready);
    rdata_d  = (s_arvalid && s_arready) ? rd_word : rdata_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      aw_got_q <= 1'b0;
      w_got_q <= 1'b0;
      bvalid_q <= 1'b0;
      rvalid_q <= 1'b0;
      awaddr_q <= '0;
      wdata_q <= '0;
      rdata_q <= '0;
      regs_q <= '0;
      start_q <= 1'b0;
      tbl_we_q <= 1'b0;
      tbl_waddr_q <= '0;
    end else begin
      aw_got_q <= aw_got_d;
      w_got_q <= w_got_d;
      bvalid_q <= bvalid_d;
      rvalid_q <= rvalid_d;
      awaddr_q <= awaddr_d;
      wdata_q <= wdata_d;
      rdata_q <= rdata_d;
      regs_q <= regs_d;
      start_q <= start_d;
      tbl_we_q <= tbl_we_d;
      tbl_waddr_q <= tbl_waddr_d;
    end
  end

  assign start = start_q;
  assign mode = regs_q[S_MODE][1:0];
  assign unit_sel = regs_q[S_UNIT][`MP_SEL_W-1:0];
  assign cfg_base = {regs_q[S_BASE_HI], regs_q[S_BASE_LO]};
  assign out_base = {regs_q[S_OUT_HI], regs_q[S_OUT_LO]};
  assign cfg_len = regs_q[S_LEN];
  assign cfg_user = regs_q[S_USER];
  assign throttle = regs_q[S_THR];
  assign tbl_we = tbl_we_q;
  assign tbl_waddr = tbl_waddr_q;
  assign tbl_wdata = wdata_q;

  logic unused;
  assign unused = &{1'b0, s_wstrb, s_araddr[1:0], s_awaddr[1:0]};

endmodule : mp_csr
