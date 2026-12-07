// Module:     tkm_loader
// Function:   Takes one frame from the input stream: writes each input word into the
//             activation buffer (slot `slot`, word w at address {slot, w}) and, unless
//             dense, unpacks the word one activation per cycle and sends its magnitude
//             to the histogram. `loaded` pulses with the frame's last magnitude (dense:
//             with its last word).
// Golden:     model/tkm.py::load_frame
// Golden-timing: model/tkm.py::loader_cycles
// Latency:    a word accepted in cycle t is written at the end of t; its activation j
//             leaves as a (registered) magnitude in cycle t+2+j; the next word is accepted
//             as the last activation is taken, so a frame takes N_IN cycles; loaded is
//             registered too, with the last magnitude (dense: IN_WORDS + 1)
// Interfaces: go (pulse: begin a frame; slot and dense stable until loaded); in_valid/
//             in_ready/in_data/in_last (input stream, in_last not used: a frame is
//             IN_WORDS words); wr_en/wr_addr/wr_data (activation buffer write port);
//             mag_valid/mag (to the histogram, no handshake); loaded (pulse)
// Parameters: IN_W, IN_ACTS, IN_WORDS, ACT_W, MAG_W, ACT_AW
`include "params.svh"

module tkm_loader (
    input logic clk,
    input logic rst_n,

    input logic go,
    input logic slot,
    input logic dense,

    input  logic             in_valid,
    output logic             in_ready,
    input  logic [`IN_W-1:0] in_data,
    input  logic             in_last,

    output logic               wr_en,
    output logic [`ACT_AW-1:0] wr_addr,
    output logic [  `IN_W-1:0] wr_data,

    output logic              mag_valid,
    output logic [`MAG_W-1:0] mag,
    output logic              loaded
);

  localparam int unsigned WORD_AW = `ACT_AW - 1;  // word index bits inside a slot
  localparam int unsigned LANE_W = $clog2(`IN_ACTS);  // activation-in-word bits

  logic active_q, active_d;  // a frame is being taken
  logic [WORD_AW:0] taken_q, taken_d;  // words accepted so far (0..IN_WORDS)
  logic have_q, have_d;  // word_q holds a word being unpacked
  logic [`IN_W-1:0] word_q, word_d;  // shifts down one activation per cycle
  logic [LANE_W-1:0] lane_q, lane_d;  // activation of the word now in word_q[ACT_W-1:0]
  logic mv_q, mv_d, loaded_q, loaded_d;  // registered magnitude valid, loaded
  logic [`MAG_W-1:0] mag_q, mag_d;
  logic in_fire, lane_last, more;
  logic signed [`ACT_W-1:0] act;

  assign more = active_q && (taken_q != (WORD_AW + 1)'(`IN_WORDS));
  assign lane_last = (lane_q == LANE_W'(`IN_ACTS - 1));
  // Dense: one word per cycle. Otherwise a new word once the held one is unpacked.
  assign in_ready = more && (dense || !have_q || lane_last);
  assign in_fire = in_valid && in_ready;

  assign wr_en = in_fire;
  assign wr_addr = {slot, taken_q[WORD_AW-1:0]};
  assign wr_data = in_data;

  // The word shifts by one activation per cycle, so the current one is always in the low
  // bits: no 32:1 multiplexer. The magnitude is registered before it fans out to the
  // histogram's 129 bins.
  assign act = word_q[`ACT_W-1:0];
  assign mag_d = act[`ACT_W-1] ? `MAG_W'(-act) : `MAG_W'(act);  // |-2^(ACT_W-1)| fits
  assign mv_d = have_q;
  assign mag = mag_q;
  assign mag_valid = mv_q;
  assign loaded = loaded_q;

  always_comb begin
    active_d = active_q;
    taken_d  = in_fire ? taken_q + 1'b1 : taken_q;
    have_d   = have_q;
    word_d   = have_q ? word_q >> `ACT_W : word_q;
    lane_d   = have_q ? lane_q + 1'b1 : lane_q;
    loaded_d = 1'b0;
    if (have_q && lane_last) have_d = 1'b0;
    if (in_fire && !dense) begin
      have_d = 1'b1;
      word_d = in_data;
      lane_d = '0;
    end
    if (dense && in_fire && taken_d == (WORD_AW + 1)'(`IN_WORDS)) begin
      loaded_d = 1'b1;
      active_d = 1'b0;
    end
    if (!dense && have_q && lane_last && !more) begin
      loaded_d = 1'b1;
      active_d = 1'b0;
    end
    if (go) begin
      active_d = 1'b1;
      taken_d  = '0;
      have_d   = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active_q <= 1'b0;
      taken_q  <= '0;
      have_q   <= 1'b0;
      word_q   <= '0;
      lane_q   <= '0;
      mv_q     <= 1'b0;
      mag_q    <= '0;
      loaded_q <= 1'b0;
    end else begin
      mv_q     <= mv_d;
      mag_q    <= mag_d;
      loaded_q <= loaded_d;
      active_q <= active_d;
      taken_q  <= taken_d;
      have_q   <= have_d;
      word_q   <= word_d;
      lane_q   <= lane_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, in_last};

endmodule : tkm_loader
