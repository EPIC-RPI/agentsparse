// Module:     spa_cfetch
// Function:   The front frame's centroid fetches: for a ranked frame, the candidates'
//             int8 centroids in ascending page order as fetch commands of at most
//             CENT_CHUNK candidates, cut where the page index is a multiple of CENT_CHUNK
//             (CENT_CHUNK = 0: one command for the frame); busy until the last is taken.
// Golden:     model/op_spa.py::cent_fetches
// Latency:    the first command 1 cycle after start; then one per cycle while taken
// Interfaces: ctrl [pulse]: start;
//             frame [static]: img_base, cent_base, page_first, n_cand, ranked;
//             c [stream]: c_valid, c_ready, c_addr, c_beats;
//             state [level]: busy
// Parameters: D, CENT_CHUNK, ADDR_W, BEAT_BYTES
`include "mp_params.svh"
`include "params.svh"

module spa_cfetch #(
    parameter int unsigned D = `D,  // channels per head (bytes of a centroid)
    parameter int unsigned CHUNK = `CENT_CHUNK,  // candidates per command (0: all)
    parameter int unsigned N_W = 16,  // bits of n_cand and page_first
    parameter int unsigned WORD_W = 32,  // bits of a descriptor base
    parameter int unsigned LEN_W = N_W + 2  // bits of a command's beats (n_cand x D / 32)
) (
    input logic                  clk,
    input logic                  rst_n,
    input logic                  start,
    input logic [`MP_ADDR_W-1:0] img_base,
    input logic [    WORD_W-1:0] cent_base,
    input logic [       N_W-1:0] page_first,
    input logic [       N_W-1:0] n_cand,
    input logic                  ranked,

    output logic                  c_valid,
    input  logic                  c_ready,
    output logic [`MP_ADDR_W-1:0] c_addr,
    output logic [     LEN_W-1:0] c_beats,
    output logic                  busy
);

  localparam int unsigned CENT_BEATS = D / `MP_BEAT_BYTES;  // beats of one centroid
  localparam int unsigned CK_W = (CHUNK > 1) ? $clog2(CHUNK) : 1;  // bits of a page in a chunk

  logic busy_q, busy_d;
  logic [N_W:0] pg_q, pg_d;  // the next candidate's page index
  logic [N_W-1:0] left_q, left_d, c, room;  // candidates left; this command's; to the cut

  // candidates to the next cut: CHUNK minus the page's place in its chunk
  always_comb begin
    room = N_W'(CHUNK);
    if (CHUNK > 1) room = N_W'(CHUNK) - N_W'(pg_q[CK_W-1:0]);
    c = (CHUNK == 0 || left_q < room) ? left_q : room;
  end

  always_comb begin
    busy_d = busy_q;
    pg_d   = pg_q;
    left_d = left_q;
    if (start && ranked) begin
      busy_d = (n_cand != '0);  // a ranked frame has candidates; none: no command
      pg_d   = (N_W + 1)'(page_first);
      left_d = n_cand;
    end else if (c_valid && c_ready) begin
      pg_d   = pg_q + (N_W + 1)'(c);
      left_d = left_q - c;
      busy_d = (left_q != c);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      busy_q <= 1'b0;
      pg_q   <= '0;
      left_q <= '0;
    end else begin
      busy_q <= busy_d;
      pg_q   <= pg_d;
      left_q <= left_d;
    end
  end

  assign c_valid = busy_q;
  assign c_addr  = img_base + `MP_ADDR_W'(cent_base) + (`MP_ADDR_W'(pg_q) << $clog2(D));
  assign c_beats = LEN_W'(c) * LEN_W'(CENT_BEATS);
  assign busy    = busy_q;

  if (CHUNK != 0 && (CHUNK & (CHUNK - 1)) != 0) begin : gen_check
    $error("spa_cfetch: CENT_CHUNK is 0 or a power of two");
  end
  if ((D & (D - 1)) != 0) begin : gen_check_d
    $error("spa_cfetch: D is a power of two (the centroid address is a shift)");
  end

endmodule : spa_cfetch
