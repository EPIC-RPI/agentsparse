// Module:     mp_drain
// Function:   Drain-mode writer: buffers the output stream and writes it to out_base in
//             order, as MAX_BURST-beat AXI write bursts plus one final shorter burst once
//             the job's last beat has arrived, so the host can compare it bit for bit.
// Golden:     model/drain.py::write_bursts
// Latency:    a burst starts 1 cycle after its beats are buffered (AW), data follows AW
// Interfaces: start [pulse]: start (restart at out_base);
//             out base [static]: out_base (page aligned, stable);
//             in [stream]: in_valid, in_ready, in_data, in_last;
//             AXI AW [stream]: m_aw* (write address);
//             AXI W [stream]: m_w* (write data);
//             AXI B [stream]: m_b* (write response);
//             idle [level]: idle (nothing buffered, every burst acknowledged)
// Parameters: BEAT_W, BEAT_BYTES, MAX_BURST, BEATS_W, ADDR_W, DRAIN_FIFO_DEPTH, LEN_W,
//             AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W
`include "mp_params.svh"

module mp_drain (
    input logic clk,
    input logic rst_n,

    input logic                  start,
    input logic [`MP_ADDR_W-1:0] out_base,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MP_BEAT_W-1:0] in_data,
    input  logic                  in_last,

    output logic                       m_awvalid,
    input  logic                       m_awready,
    output logic [     `MP_ADDR_W-1:0] m_awaddr,
    output logic [  `MP_AXI_LEN_W-1:0] m_awlen,
    output logic [ `MP_AXI_SIZE_W-1:0] m_awsize,
    output logic [`MP_AXI_BURST_W-1:0] m_awburst,
    output logic                       m_wvalid,
    input  logic                       m_wready,
    output logic [     `MP_BEAT_W-1:0] m_wdata,
    output logic [ `MP_BEAT_BYTES-1:0] m_wstrb,
    output logic                       m_wlast,
    input  logic                       m_bvalid,
    output logic                       m_bready,

    output logic idle
);

  localparam int unsigned CNT_W = $clog2(`MP_DRAIN_FIFO_DEPTH + 1);  // FIFO occupancy bits
  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam logic [`MP_AXI_BURST_W-1:0] BURST_INCR = 1;  // AXI burst type INCR
  localparam logic [`MP_AXI_SIZE_W-1:0] SIZE = `MP_AXI_SIZE_W'(BB_BITS);  // AXI size: one beat

  typedef enum logic [1:0] {
    IDLE,
    ADDR,
    DATA
  } state_e;

  state_e state_q, state_d;
  logic [`MP_BEATS_W-1:0] len_q, len_d;  // beats in the current burst
  logic [`MP_BEATS_W-1:0] beat_q, beat_d;  // beat index within the burst
  logic [`MP_ADDR_W-1:0] written_q, written_d;  // beats issued so far (address offset)
  logic [`MP_LEN_W-1:0] aw_cnt_q, aw_cnt_d, b_cnt_q, b_cnt_d;  // bursts issued / acked
  logic last_seen_q, last_seen_d;  // the job's last beat is buffered
  logic [CNT_W-1:0] count;
  logic pop_valid, pop_ready, w_fire;
  logic [`MP_BEATS_W-1:0] burst_len;

  asp_fifo #(
      .WIDTH(`MP_BEAT_W),
      .DEPTH(`MP_DRAIN_FIFO_DEPTH)
  ) u_buf (
      .clk,
      .rst_n,
      .push_valid(in_valid),
      .push_ready(in_ready),
      .push_data (in_data),
      .pop_valid (pop_valid),
      .pop_ready (pop_ready),
      .pop_data  (m_wdata),
      .count     (count)
  );

  assign burst_len = (count >= CNT_W'(`MP_MAX_BURST)) ? `MP_BEATS_W'(`MP_MAX_BURST)
                                                       : `MP_BEATS_W'(count);
  assign m_awvalid = (state_q == ADDR);
  assign m_awaddr = out_base + (written_q << BB_BITS);
  assign m_awlen = `MP_AXI_LEN_W'(len_q) - `MP_AXI_LEN_W'(1);
  assign m_awsize = SIZE;
  assign m_awburst = BURST_INCR;
  assign m_wvalid = (state_q == DATA) && pop_valid;
  assign m_wstrb = '1;
  assign m_wlast = (beat_q == len_q - `MP_BEATS_W'(1));
  assign m_bready = 1'b1;
  assign w_fire = m_wvalid && m_wready;
  assign pop_ready = (state_q == DATA) && m_wready;
  assign idle = (state_q == IDLE) && (count == '0) && (aw_cnt_q == b_cnt_q);

  always_comb begin
    state_d = state_q;
    len_d = len_q;
    beat_d = beat_q;
    written_d = written_q;
    aw_cnt_d = aw_cnt_q + `MP_LEN_W'(m_awvalid && m_awready);
    b_cnt_d = b_cnt_q + `MP_LEN_W'(m_bvalid);
    last_seen_d = last_seen_q || (in_valid && in_ready && in_last);
    unique case (state_q)
      IDLE: begin
        if (count >= CNT_W'(`MP_MAX_BURST) || (last_seen_q && count != '0)) begin
          state_d = ADDR;
          len_d   = burst_len;
        end
      end
      ADDR: begin
        if (m_awready) begin
          state_d = DATA;
          beat_d = '0;
          written_d = written_q + `MP_ADDR_W'(len_q);
        end
      end
      default: begin  // DATA
        if (w_fire) begin
          beat_d = beat_q + `MP_BEATS_W'(1);
          if (m_wlast) state_d = IDLE;
        end
      end
    endcase
    if (start) begin
      written_d   = '0;
      last_seen_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      len_q <= '0;
      beat_q <= '0;
      written_q <= '0;
      aw_cnt_q <= '0;
      b_cnt_q <= '0;
      last_seen_q <= 1'b0;
    end else begin
      state_q <= state_d;
      len_q <= len_d;
      beat_q <= beat_d;
      written_q <= written_d;
      aw_cnt_q <= aw_cnt_d;
      b_cnt_q <= b_cnt_d;
      last_seen_q <= last_seen_d;
    end
  end

endmodule : mp_drain
