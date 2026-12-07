// Module:     op_eng_count
// Function:   One engine's port counters, cleared at start: during the call, read
//             requests and beats delivered at its request/response port, cycles with its
//             AXI read port in use (op_active), the most bursts outstanding; from start
//             on (some come after done), write bursts acknowledged (0 without a write
//             port). Requests (32 bits) and acknowledgements (16 bits) saturate.
// Golden:     model/engines.py::count
// Latency:    1 cycle (events -> counts), active cycles 2 cycles (op_active)
// Interfaces: start [pulse]: start (clear); run [level]: run (the call is running;
//               gates every count but the acknowledgements);
//             events [level]: req_fire, rsp_fire, b_fire, occupancy, arvalid, rvalid;
//             counts [level]: requests, beats, active, occ_max, wr_acks
// Parameters: CNT_W, OCC_W
`include "mp_params.svh"

module op_eng_count (
    input logic clk,
    input logic rst_n,

    input logic                 start,
    input logic                 run,
    input logic                 req_fire,
    input logic                 rsp_fire,
    input logic                 b_fire,
    input logic [`MP_OCC_W-1:0] occupancy,
    input logic                 arvalid,
    input logic                 rvalid,

    output logic [         31:0] requests,
    output logic [`MP_CNT_W-1:0] beats,
    output logic [`MP_CNT_W-1:0] active,
    output logic [         15:0] occ_max,
    output logic [         15:0] wr_acks
);

  logic [31:0] req_q, req_d;
  logic [`MP_CNT_W-1:0] beats_q, beats_d;
  logic [15:0] occ_q, occ_d, wr_q, wr_d;

  always_comb begin
    // the 32- and 16-bit counts saturate: an all-ones value means "this many or more"
    req_d   = req_q + 32'(run && req_fire && req_q != '1);
    beats_d = beats_q + `MP_CNT_W'(run && rsp_fire);
    wr_d    = wr_q + 16'(b_fire && wr_q != '1);  // not only while run: B after done
    occ_d   = (run && 16'(occupancy) > occ_q) ? 16'(occupancy) : occ_q;
    if (start) begin
      req_d   = '0;
      beats_d = '0;
      wr_d    = '0;
      occ_d   = '0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      req_q   <= '0;
      beats_q <= '0;
      occ_q   <= '0;
      wr_q    <= '0;
    end else begin
      req_q   <= req_d;
      beats_q <= beats_d;
      occ_q   <= occ_d;
      wr_q    <= wr_d;
    end
  end

  op_active u_active (
      .clk,
      .rst_n,
      .clear(start),
      .run,
      .occupancy,
      .arvalid,
      .rvalid,
      .count(active)
  );

  assign requests = req_q;
  assign beats    = beats_q;
  assign occ_max  = occ_q;
  assign wr_acks  = wr_q;

endmodule : op_eng_count
