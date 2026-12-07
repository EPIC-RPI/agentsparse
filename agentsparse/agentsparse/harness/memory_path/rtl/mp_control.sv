// Module:     mp_control
// Function:   The wrapper's control side: reset synchronizer, the AXI-Lite registers, the
//             host-written side table, the job state (run from start to the unit's done;
//             busy until the drain and the checksum are idle too) and the counters.
// Golden:     model/counters.py::count
// Latency:    START write -> unit start 1 cycle; unit done -> run low 1 cycle
// Interfaces: reset [level]: ap_rst_n, rst_n (ap_rst_n in; rst_n out, synchronous, released
//               after 2 cycles);
//             cell reset [level]: rst_ni (out, registered: the synchronizer's output, rst_n
//               itself; the units' vendored cells, harness/reset.py);
//             AXI-Lite AW [stream]: s_aw* (one transaction per channel at a time);
//             AXI-Lite W [stream]: s_w* (full-word writes);
//             AXI-Lite B [stream]: s_b* (OKAY responses);
//             AXI-Lite AR [stream]: s_ar*;
//             AXI-Lite R [stream]: s_r*;
//             start [pulse]: start (out);
//             run [level]: run (out, high while a job runs);
//             job config [static]: mode, unit_sel, cfg_*, out_base, pattern (out);
//             side table [memory]: tbl_addr -> tbl_data (next cycle);
//             done [pulse]: done (in);
//             idle [level]: drain_idle, csum_idle (in);
//             events [pulse]: req_fire, rsp_fire, req_stall, rsp_stall, out_fire, out_stall
//               (counter events, in);
//             event sizes [level]: req_beats, occupancy (in);
//             checksum [level]: checksum (in)
// Parameters: ADDR_W, LEN_W, CFG_W, TBL_AW, TBL_DW, BEATS_W, OCC_W, N_COUNTERS, CNT_W,
//             CSUM_W, PATTERN_W, SEL_W, AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"

module mp_control #(
    parameter int unsigned N_UNITS = 1  // units behind the unit select
) (
    input  logic clk,
    input  logic ap_rst_n,
    output logic rst_n,
    output logic rst_ni,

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
    output logic                     run,
    output logic [              1:0] mode,
    output logic [    `MP_SEL_W-1:0] unit_sel,
    output logic [   `MP_ADDR_W-1:0] cfg_base,
    output logic [   `MP_ADDR_W-1:0] out_base,
    output logic [    `MP_LEN_W-1:0] cfg_len,
    output logic [    `MP_CFG_W-1:0] cfg_user,
    output logic [`MP_PATTERN_W-1:0] pattern,
    input  logic [   `MP_TBL_AW-1:0] tbl_addr,
    output logic [   `MP_TBL_DW-1:0] tbl_data,

    input logic                   done,
    input logic                   drain_idle,
    input logic                   csum_idle,
    input logic                   req_fire,
    input logic [`MP_BEATS_W-1:0] req_beats,
    input logic                   rsp_fire,
    input logic                   req_stall,
    input logic                   rsp_stall,
    input logic                   out_fire,
    input logic                   out_stall,
    input logic [  `MP_OCC_W-1:0] occupancy,
    input logic [ `MP_CSUM_W-1:0] checksum
);

  logic run_q, run_d, busy, csr_start, tbl_we;
  logic [`MP_TBL_AW-1:0] tbl_waddr;
  logic [`MP_TBL_DW-1:0] tbl_wdata;
  logic [`MP_CNT_W*`MP_N_COUNTERS-1:0] counters;

  // Reset synchronizer: the library's sync (two stages, as the hand-written copy had; its
  // own reset tied off, so its flops hold no reset either, and it carries the
  // synchronizer attributes async_reg / dont_touch). Its output is a flop, so it is also
  // the units' cell reset rst_ni (harness/reset.py): a vendored cell leaves reset on the
  // same edge as the unit's own flops. (A second instance for rst_ni alone was merged
  // back into this one by Vivado: an identical clone.)
  sync #(
      .STAGES    (2),
      .ResetValue(1'b0)
  ) u_rst_sync (
      .clk_i   (clk),
      .rst_ni  (1'b1),
      .serial_i(ap_rst_n),
      .serial_o(rst_n)
  );

  assign rst_ni = rst_n;

  // A start while a job or its drain is still in progress is ignored.
  assign start = csr_start && !busy;
  assign busy  = run_q || !drain_idle || !csum_idle;
  assign run_d = start || (run_q && !done);
  always_ff @(posedge clk) begin
    if (!rst_n) run_q <= 1'b0;
    else run_q <= run_d;
  end
  assign run = run_q;

  mp_csr #(
      .N_UNITS(N_UNITS)
  ) u_csr (
      .clk,
      .rst_n,
      .s_awvalid,
      .s_awready,
      .s_awaddr,
      .s_wvalid,
      .s_wready,
      .s_wdata,
      .s_wstrb,
      .s_bvalid,
      .s_bready,
      .s_bresp,
      .s_arvalid,
      .s_arready,
      .s_araddr,
      .s_rvalid,
      .s_rready,
      .s_rdata,
      .s_rresp,
      .start   (csr_start),
      .mode,
      .unit_sel,
      .cfg_base,
      .out_base,
      .cfg_len,
      .cfg_user,
      .throttle(pattern),
      .tbl_we,
      .tbl_waddr,
      .tbl_wdata,
      .status  ({drain_idle, run_q, busy}),
      .counters,
      .checksum
  );

  asp_ram_sdp #(
      .AW(`MP_TBL_AW),
      .DW(`MP_TBL_DW)
  ) u_table (
      .clk,
      .wr_en  (tbl_we),
      .wr_addr(tbl_waddr),
      .wr_data(tbl_wdata),
      .rd_addr(tbl_addr),
      .rd_data(tbl_data)
  );

  mp_counters u_counters (
      .clk,
      .rst_n,
      .clear(start),
      .run  (run_q),
      .req_fire,
      .req_beats,
      .rsp_fire,
      .req_stall,
      .rsp_stall,
      .out_fire,
      .out_stall,
      .occupancy,
      .counters
  );

endmodule : mp_control
