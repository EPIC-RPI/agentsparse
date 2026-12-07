// Module:     mp_vendored_probe
// Function:   Packaging fixture: the memory-path baseline (mp_passthrough) with vendored
//             PULP cells beside it that need every kind of file a packaged kernel must
//             carry: a package (lzc imports cf_math_pkg), the register macros
//             (stream_register: common_cells/registers.svh), the assertion macros
//             (spill_register_flushable: common_cells/assertions.svh) and the AXI typedef
//             macros (axi/typedef.svh, whose types name axi_pkg). The cells' outputs are
//             unused: the fixture is elaborated, never run.
// Golden:     model/passthrough.py::run (the wrapped baseline)
// Latency:    that of mp_passthrough
// Interfaces: those of mp_passthrough
// Parameters: those of mp_passthrough
`include "mp_params.svh"
`include "axi/typedef.svh"

module mp_vendored_probe (
    input logic clk,
    input logic rst_n,

    input  logic                  start,
    output logic                  done,
    input  logic [`MP_ADDR_W-1:0] cfg_base,
    input  logic [ `MP_LEN_W-1:0] cfg_len,
    input  logic [ `MP_CFG_W-1:0] cfg_user,

    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag,

    input  logic                  rsp_valid,
    output logic                  rsp_ready,
    input  logic [`MP_BEAT_W-1:0] rsp_data,
    input  logic [ `MP_TAG_W-1:0] rsp_tag,
    input  logic                  rsp_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last
);

  typedef logic [`MP_ADDR_W-1:0] probe_addr_t;
  typedef logic [`MP_TAG_W-1:0] probe_id_t;
  typedef logic [`MP_BEAT_W-1:0] probe_data_t;
  typedef logic [`MP_BEAT_BYTES-1:0] probe_strb_t;
  typedef logic [0:0] probe_user_t;
  `AXI_TYPEDEF_ALL(probe, probe_addr_t, probe_id_t, probe_data_t, probe_strb_t, probe_user_t)

  probe_req_t probe_req;
  logic [2:0] probe_cnt;
  logic probe_empty, probe_ready, probe_valid, probe_sready, probe_svalid;
  logic [7:0] probe_data, probe_sdata;

  assign probe_req = '0;

  mp_passthrough u_base (.*);

  lzc #(
      .WIDTH(8),
      .MODE (1'b1)
  ) u_lzc (
      .in_i   (cfg_user[7:0]),
      .cnt_o  (probe_cnt),
      .empty_o(probe_empty)
  );

  stream_register #(
      .T(logic [7:0])
  ) u_reg (
      .clk_i     (clk),
      .rst_ni    (rst_n),
      .clr_i     (1'b0),
      .testmode_i(1'b0),
      .valid_i   (start),
      .ready_o   (probe_ready),
      .data_i    (cfg_user[7:0]),
      .valid_o   (probe_valid),
      .ready_i   (1'b1),
      .data_o    (probe_data)
  );

  spill_register_flushable #(
      .T(logic [7:0])
  ) u_spill (
      .clk_i  (clk),
      .rst_ni (rst_n),
      .valid_i(start),
      .flush_i(1'b0),
      .ready_o(probe_sready),
      .data_i (cfg_user[15:8]),
      .valid_o(probe_svalid),
      .ready_i(1'b1),
      .data_o (probe_sdata)
  );

endmodule : mp_vendored_probe
