// Module:     st_axil_rd
// Function:   Splits the kernel's AXI-Lite read channels: a read at or above STAT_BASE is
//             answered here from the selected stream unit's status (magic, counter count,
//             counters, checksum); every other read goes to the memory-path registers.
//             Writes are not touched (the window is read-only).
// Golden:     model/status.py::read
// Latency:    a status read returns 1 cycle after its AR is accepted; a register read as
//             the memory-path registers answer it (AR and R pass through)
// Interfaces: s_ar*/s_r* (AXI-Lite read channels from the host); m_ar*/m_r* (to the
//             memory-path registers); stat ({checksum, counters} of the selected unit)
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXI_RESP_W (memory-path); STAT_BASE, STAT_MAGIC,
//             STAT_W, N_COUNTERS (stream)
`include "mp_params.svh"
`include "st_params.svh"

module st_axil_rd (
    input logic clk,
    input logic rst_n,

    input  logic                       s_arvalid,
    output logic                       s_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic                       s_rvalid,
    input  logic                       s_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s_rresp,

    output logic                       m_arvalid,
    input  logic                       m_arready,
    output logic [`MP_AXIL_ADDR_W-1:0] m_araddr,
    input  logic                       m_rvalid,
    output logic                       m_rready,
    input  logic [`MP_AXIL_DATA_W-1:0] m_rdata,
    input  logic [ `MP_AXI_RESP_W-1:0] m_rresp,

    input logic [`ST_STAT_W-1:0] stat
);

  localparam int unsigned DW = `MP_AXIL_DATA_W;  // register bits
  localparam int unsigned WORDS = `ST_STAT_W / DW;  // status words after magic and count
  localparam int unsigned IDX_W = `MP_AXIL_ADDR_W - 2;  // register word-index bits
  localparam logic [IDX_W-1:0] BASE_IDX = IDX_W'(`ST_STAT_BASE / 4);  // window start
  localparam int unsigned HEAD = 2;  // words before the status: magic, counter count

  logic local_rd, local_fire;
  logic [IDX_W-1:0] idx;  // word index inside the window
  logic [DW-1:0] word;
  logic lv_q, lv_d;  // a status read's data is waiting on R
  logic [DW-1:0] ld_q, ld_d;
  logic mp_busy_q, mp_busy_d;  // a read was forwarded and its R has not returned

  assign local_rd = s_araddr[`MP_AXIL_ADDR_W-1:2] >= BASE_IDX;
  assign idx = s_araddr[`MP_AXIL_ADDR_W-1:2] - BASE_IDX;
  assign local_fire = s_arvalid && local_rd && !lv_q && !mp_busy_q;

  always_comb begin
    word = '0;
    if (idx == '0) word = DW'(`ST_STAT_MAGIC);
    else if (idx == IDX_W'(1)) word = DW'(`ST_N_COUNTERS);
    else if (int'(idx) < HEAD + WORDS) word = stat[DW*(int'(idx)-HEAD)+:DW];
  end

  assign s_arready = local_rd ? (!lv_q && !mp_busy_q) : (m_arready && !lv_q);
  assign m_arvalid = s_arvalid && !local_rd && !lv_q;
  assign m_araddr  = s_araddr;
  assign s_rvalid  = lv_q || m_rvalid;
  assign s_rdata   = lv_q ? ld_q : m_rdata;
  assign s_rresp   = lv_q ? '0 : m_rresp;  // OKAY for a status read
  assign m_rready  = s_rready && !lv_q;

  always_comb begin
    lv_d      = lv_q && !s_rready;
    ld_d      = ld_q;
    mp_busy_d = mp_busy_q;
    if (local_fire) begin
      lv_d = 1'b1;
      ld_d = word;
    end
    if (m_arvalid && m_arready) mp_busy_d = 1'b1;
    else if (m_rvalid && m_rready) mp_busy_d = 1'b0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      lv_q      <= 1'b0;
      ld_q      <= '0;
      mp_busy_q <= 1'b0;
    end else begin
      lv_q      <= lv_d;
      ld_q      <= ld_d;
      mp_busy_q <= mp_busy_d;
    end
  end

endmodule : st_axil_rd
