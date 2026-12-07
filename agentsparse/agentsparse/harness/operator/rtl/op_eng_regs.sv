// Module:     op_eng_regs
// Function:   The engine array's registers, on the AXI-Lite bus beside op_csr: each
//             engine's resident operand table (entries 1..3: base, bytes) and its port
//             counters (op_eng_count), ENG_INFO and ENG_MAGIC. It answers no handshake:
//             op_csr does, for every address (it drops writes and reads 0 outside its
//             map), and this module watches them. op_csr holds an accepted AW (W) until
//             its write is done, so its awready (wready) low means one is held; a write
//             is done when both are held and the response channel is free. The read
//             word is registered at op_csr's read-address handshake; the kernel top ORs
//             it with op_csr's (0 for these addresses).
// Golden:     model/engines.py::RegisterBank
// Latency:    a write takes effect on op_csr's write cycle; read word 1 cycle after the
//             read-address handshake, as op_csr's
// Interfaces: AXI-Lite [observed]: s_awvalid, s_awready, s_awaddr, s_wvalid, s_wready,
//             s_wdata, s_bvalid, s_bready, s_arvalid, s_arready, s_araddr; rdata [level];
//             tables [level]: e_opnd_base, e_opnd_bytes (engine k entry j at slice 3k+j-1);
//             counts [level]: e_requests, e_beats, e_active, e_occ_max, e_wr_acks
// Parameters: N_ENG, UNIT_IDX (the array's unit-select index), WR_PORT, ADDR_W,
//             AXIL_ADDR_W, AXIL_DATA_W, CNT_W, OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_eng_regs #(
    parameter int unsigned N_ENG    = 2,
    parameter int unsigned UNIT_IDX = 1,
    parameter bit          WR_PORT  = 1'b0
) (
    input logic clk,
    input logic rst_n,

    input  logic                       s_awvalid,
    input  logic                       s_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_awaddr,
    input  logic                       s_wvalid,
    input  logic                       s_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s_wdata,
    input  logic                       s_bvalid,
    input  logic                       s_bready,
    input  logic                       s_arvalid,
    input  logic                       s_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s_araddr,
    output logic [`MP_AXIL_DATA_W-1:0] rdata,

    output logic [   N_ENG*3*`MP_ADDR_W-1:0] e_opnd_base,
    output logic [N_ENG*3*`OP_OPND_BYTES_W-1:0] e_opnd_bytes,

    input logic [          N_ENG*32-1:0] e_requests,
    input logic [N_ENG*`MP_CNT_W-1:0] e_beats,
    input logic [N_ENG*`MP_CNT_W-1:0] e_active,
    input logic [          N_ENG*16-1:0] e_occ_max,
    input logic [          N_ENG*16-1:0] e_wr_acks
);

  localparam int unsigned DW = `MP_AXIL_DATA_W;
  localparam int unsigned RI_W = `MP_AXIL_ADDR_W - 2;  // word-index bits
  localparam int unsigned RW = 9;  // read-write words per engine: 3 entries x 3 words
  localparam logic [RI_W-1:0] R_INFO = 'h080, R_MAGIC = 'h081;  // 0x200, 0x204
  localparam logic [DW-1:0] MAGIC = 'h4F504531;  // "OPE1"
  localparam logic [DW-1:0] INFO = DW'(N_ENG | (UNIT_IDX << 8) | (int'(WR_PORT) << 16));

  if (`MP_ADDR_W != 2 * DW || `OP_OPND_BYTES_W != DW || `MP_CNT_W != 2 * DW || RI_W != 10
      || N_ENG > 32) begin : gen_check
    $error("op_eng_regs: 64-bit addresses and counters, 32-bit words, 4 KiB, 32 engines");
  end

  logic [RI_W-1:0] awaddr_q, awaddr_d, raddr;
  logic [DW-1:0] wdata_q, wdata_d, rdata_q, rdata_d, rd_word;
  logic [N_ENG*RW-1:0][DW-1:0] regs_q, regs_d;
  logic do_write;
  logic [4:0] w_eng, r_eng;  // engine k's 16 words from word 0x100 + 16 k (0x400 + 0x40 k)
  logic [3:0] r_word;
  logic [RI_W-1:0] w_rel, r_rel;
  logic w_in, r_in;

  // op_csr: awready = !aw_got, wready = !w_got, bvalid registered (op_csr.sv)
  assign do_write = !s_awready && !s_wready && (!s_bvalid || s_bready);
  assign raddr    = s_araddr[`MP_AXIL_ADDR_W-1:2];
  assign w_rel    = awaddr_q - RI_W'(16'h100);
  assign r_rel    = raddr - RI_W'(16'h100);
  assign w_in     = awaddr_q >= RI_W'(16'h100) && w_rel < RI_W'(16 * N_ENG);
  assign r_in     = raddr >= RI_W'(16'h100) && r_rel < RI_W'(16 * N_ENG);
  assign w_eng    = w_rel[8:4];
  assign r_eng    = r_rel[8:4];
  assign r_word   = raddr[3:0];

  always_comb begin
    awaddr_d = (s_awvalid && s_awready) ? s_awaddr[`MP_AXIL_ADDR_W-1:2] : awaddr_q;
    wdata_d  = (s_wvalid && s_wready) ? s_wdata : wdata_q;
    regs_d   = regs_q;
    if (do_write && w_in && awaddr_q[3:0] < 4'(RW))
      regs_d[int'(w_eng)*RW+int'(awaddr_q[3:0])] = wdata_q;
  end

  always_comb begin
    rd_word = '0;
    if (raddr == R_INFO) rd_word = INFO;
    else if (raddr == R_MAGIC) rd_word = MAGIC;
    else if (r_in) begin
      unique case (r_word)
        4'd10: rd_word = e_beats[`MP_CNT_W*int'(r_eng)+:DW];
        4'd11: rd_word = e_beats[`MP_CNT_W*int'(r_eng)+DW+:DW];
        4'd12: rd_word = e_active[`MP_CNT_W*int'(r_eng)+:DW];
        4'd13: rd_word = e_active[`MP_CNT_W*int'(r_eng)+DW+:DW];
        4'd14: rd_word = e_requests[32*int'(r_eng)+:32];
        4'd15: rd_word = {e_wr_acks[16*int'(r_eng)+:16], e_occ_max[16*int'(r_eng)+:16]};
        4'd9:  rd_word = '0;
        default: rd_word = regs_q[int'(r_eng)*RW+int'(r_word)];
      endcase
    end
    rdata_d = (s_arvalid && s_arready) ? rd_word : rdata_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      awaddr_q <= '0;
      wdata_q  <= '0;
      rdata_q  <= '0;
      for (int unsigned i = 0; i < N_ENG * RW; i++) regs_q[i] <= '0;  // 32 engines: 9216 bits
    end else begin
      awaddr_q <= awaddr_d;
      wdata_q  <= wdata_d;
      rdata_q  <= rdata_d;
      regs_q   <= regs_d;
    end
  end

  assign rdata = rdata_q;

  always_comb begin
    for (int unsigned k = 0; k < N_ENG; k++) begin
      for (int unsigned j = 0; j < 3; j++) begin
        e_opnd_base[`MP_ADDR_W*(3*k+j)+:`MP_ADDR_W] = {regs_q[k*RW+3*j+1], regs_q[k*RW+3*j]};
        e_opnd_bytes[DW*(3*k+j)+:DW] = regs_q[k*RW+3*j+2];
      end
    end
  end

  logic unused;
  assign unused = &{1'b0, s_araddr[1:0], s_awaddr[1:0]};

endmodule : op_eng_regs
