// Module:     mc_port
// Function:   Simulation only: what stands between a memory-path unit and the controller
//             on the site card. At most PORT_LIMIT requests outstanding (accepted, last
//             beat not yet returned; 0: no limit), and every response beat held until
//             PORT_DELAY cycles after it left the controller (0: passed straight on).
// Golden:     model/port.py::port_trace
// Latency:    requests combinational; responses PORT_DELAY cycles (at least 1 when the
//             delay line is on)
// Interfaces: up_req_* / up_rsp_* (the unit's side); dn_req_* / dn_rsp_* (the
//             controller's side); all valid/ready
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, QA_W, PORT_LIMIT, PORT_DELAY,
//             PORT_FIFO_DEPTH, TS_W
//
// The card's port holds 17 requests at most (measured, memory-path README) and its
// platform path adds about 165 ns (profile section 6): a controller study can put both in
// front of the model controller to separate them from the controller's own behaviour.
`include "mc_params.svh"

module mc_port (
    input logic clk,
    input logic rst_n,

    input  logic                   up_req_valid,
    output logic                   up_req_ready,
    input  logic [ `MC_ADDR_W-1:0] up_req_addr,
    input  logic [`MC_BEATS_W-1:0] up_req_beats,
    input  logic [  `MC_TAG_W-1:0] up_req_tag,
    output logic                   up_rsp_valid,
    input  logic                   up_rsp_ready,
    output logic [ `MC_BEAT_W-1:0] up_rsp_data,
    output logic [  `MC_TAG_W-1:0] up_rsp_tag,
    output logic                   up_rsp_last,

    output logic                   dn_req_valid,
    input  logic                   dn_req_ready,
    output logic [ `MC_ADDR_W-1:0] dn_req_addr,
    output logic [`MC_BEATS_W-1:0] dn_req_beats,
    output logic [  `MC_TAG_W-1:0] dn_req_tag,
    input  logic                   dn_rsp_valid,
    output logic                   dn_rsp_ready,
    input  logic [ `MC_BEAT_W-1:0] dn_rsp_data,
    input  logic [  `MC_TAG_W-1:0] dn_rsp_tag,
    input  logic                   dn_rsp_last
);

  localparam int unsigned OW = 16;  // outstanding-request counter bits
  localparam int unsigned FW = `MC_BEAT_W + `MC_TAG_W + 1 + `MC_TS_W;  // delay-line word

  logic [OW-1:0] out_q, out_d;  // requests accepted, last beat not yet returned
  logic [`MC_TS_W-1:0] now_q, now_d, ts;
  logic open, req_fire, rsp_done;

  assign open = (`MC_PORT_LIMIT == 0) || (out_q < OW'(`MC_PORT_LIMIT));
  assign dn_req_valid = up_req_valid && open;
  assign up_req_ready = dn_req_ready && open;
  assign dn_req_addr = up_req_addr;
  assign dn_req_beats = up_req_beats;
  assign dn_req_tag = up_req_tag;
  assign req_fire = up_req_valid && up_req_ready;
  assign rsp_done = up_rsp_valid && up_rsp_ready && up_rsp_last;
  assign out_d = out_q + OW'(req_fire) - OW'(rsp_done);
  assign now_d = now_q + `MC_TS_W'(1);

  if (`MC_PORT_DELAY == 0) begin : gen_direct
    assign up_rsp_valid = dn_rsp_valid;
    assign dn_rsp_ready = up_rsp_ready;
    assign up_rsp_data  = dn_rsp_data;
    assign up_rsp_tag   = dn_rsp_tag;
    assign up_rsp_last  = dn_rsp_last;
    assign ts           = now_q;
  end else begin : gen_delay
    logic pop_valid, due;
    logic [$clog2(`MC_PORT_FIFO_DEPTH+1)-1:0] fill;
    asp_fifo #(
        .WIDTH(FW),
        .DEPTH(`MC_PORT_FIFO_DEPTH)
    ) u_line (
        .clk,
        .rst_n,
        .push_valid(dn_rsp_valid),
        .push_ready(dn_rsp_ready),
        .push_data({now_q, dn_rsp_last, dn_rsp_tag, dn_rsp_data}),
        .pop_valid,
        .pop_ready(up_rsp_ready && due),
        .pop_data({ts, up_rsp_last, up_rsp_tag, up_rsp_data}),
        .count(fill)
    );
    assign due = (now_q - ts) >= `MC_TS_W'(`MC_PORT_DELAY);  // held long enough
    assign up_rsp_valid = pop_valid && due;
    logic unused_fill;
    assign unused_fill = &{1'b0, fill};
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_q <= '0;
      now_q <= '0;
    end else begin
      out_q <= out_d;
      now_q <= now_d;
    end
  end

  // The time stamp is only compared on the delay line; the fill level is not needed.
  logic unused;
  assign unused = &{1'b0, ts};

endmodule : mc_port
