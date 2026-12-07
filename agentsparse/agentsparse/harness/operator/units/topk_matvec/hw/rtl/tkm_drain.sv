// Module:     tkm_drain
// Function:   Streams one frame's results out of the accumulator RAM: word b (outputs
//             LANES*b ..) is read, each ACC_W-bit accumulator is sign-extended to an
//             OUT_LANE_W-bit lane, and the word is cut into OUT_W-bit output beats, low
//             lane first; out_last marks the frame's last beat.
// Golden:     model/tkm.py::drain_beats
// Golden-timing: model/tkm.py::drain_cycles
// Latency:    first beat valid 2 cycles after go (one to read word 0); then one beat per
//             cycle while out_ready: N_OUT * OUT_LANE_W / OUT_W beats per frame
// Interfaces: go (pulse; the RAM holds the frame's final sums); accumulator RAM read port
//             rd_addr -> rd_data (one cycle); out_valid/out_ready/out_data/out_last
//             (output stream); done (pulse with the out_last transfer)
// Parameters: N_OUT, W_W, ACC_W, OUT_LANE_W, BEAT_W, OUT_W
`include "params.svh"
`include "mp_params.svh"

module tkm_drain #(
    parameter int unsigned LANES = `MP_BEAT_W / `W_W,  // accumulators per RAM word
    parameter int unsigned AW = $clog2(`N_OUT * `W_W / `MP_BEAT_W)  // log2 RAM words
) (
    input logic clk,
    input logic rst_n,

    input logic go,

    output logic [AW-1:0] rd_addr,
    input logic [LANES*`ACC_W-1:0] rd_data,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`MP_OUT_W-1:0] out_data,
    output logic                 out_last,
    output logic                 done
);

  localparam int unsigned WIDE_W = LANES * `OUT_LANE_W;  // bits of one widened word

  typedef enum logic [1:0] {
    S_IDLE,   // waiting for go
    S_PRIME,  // the RAM reads word 0
    S_RUN     // word ptr_q is offered to the width adapter
  } state_e;

  state_e state_q, state_d;
  logic [AW-1:0] ptr_q, ptr_d;  // word offered this cycle
  logic [WIDE_W-1:0] wide;
  logic wide_valid, wide_ready, wide_last, wide_fire;

  always_comb begin
    for (int unsigned l = 0; l < LANES; l++) begin
      wide[`OUT_LANE_W*l+:`OUT_LANE_W] = `OUT_LANE_W'($signed(rd_data[`ACC_W*l+:`ACC_W]));
    end
  end

  assign wide_valid = (state_q == S_RUN);
  assign wide_last = (ptr_q == {AW{1'b1}});
  assign wide_fire = wide_valid && wide_ready;
  // The RAM's output register follows rd_addr: ask for the next word as this one leaves.
  assign rd_addr = wide_fire ? ptr_q + 1'b1 : ptr_q;
  assign done = out_valid && out_ready && out_last;

  always_comb begin
    state_d = state_q;
    ptr_d   = wide_fire ? ptr_q + 1'b1 : ptr_q;
    if (state_q == S_PRIME) state_d = S_RUN;
    if (wide_fire && wide_last) state_d = S_IDLE;
    if (go) begin
      state_d = S_PRIME;
      ptr_d   = '0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      ptr_q   <= '0;
    end else begin
      state_q <= state_d;
      ptr_q   <= ptr_d;
    end
  end

  asp_width #(
      .IN_W (WIDE_W),
      .OUT_W(`MP_OUT_W)
  ) u_width (
      .clk,
      .rst_n,
      .in_valid(wide_valid),
      .in_ready(wide_ready),
      .in_data (wide),
      .in_last (wide_last),
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

endmodule : tkm_drain
