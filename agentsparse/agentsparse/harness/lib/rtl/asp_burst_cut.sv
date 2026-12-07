// Module:     asp_burst_cut
// Function:   Cuts one contiguous read (beat-aligned byte address, length in beats) into
//             requests of at most MAX_BURST beats that never cross a PAGE_BYTES boundary,
//             issued in address order, and holds a request back while MAX_OUT requests
//             are outstanding (issued, their completion not yet signalled on cpl).
// Golden:     model/asp_burst_cut.py::bursts
// Latency:    first request offered 1 cycle after the command is accepted; then one per
//             cycle while req_ready is high and fewer than MAX_OUT are outstanding
// Interfaces: cmd [stream]: cmd_valid, cmd_ready, cmd_addr, cmd_beats (accepted when
//             no read is being cut); req [stream]: req_valid, req_ready, req_addr,
//             req_beats; cpl [level]: cpl (pulse: one outstanding request completed);
//             status [level]: idle (nothing being cut, nothing outstanding)
// Parameters: none (module parameters ADDR_W, LEN_W, BEAT_BYTES, PAGE_BYTES, MAX_BURST,
//             MAX_OUT, set by each instance)
//
// Lifted from a sparse-attention study's kv_burst.sv (the clean standalone copy of the cut the
// harnesses wrote inline: mp_passthrough, mp_dup, mp_zip_issue, op_ds_fetch), with module
// parameters and the outstanding-request limit added. Not PULP's axi_burst_splitter,
// which turns bursts into single beats.

module asp_burst_cut #(
    parameter int unsigned ADDR_W = 64,  // byte address bits
    parameter int unsigned LEN_W = 16,  // bits of a command's length in beats
    parameter int unsigned BEAT_BYTES = 32,  // bytes per beat, a power of two
    parameter int unsigned PAGE_BYTES = 4096,  // no request crosses a multiple of this
    parameter int unsigned MAX_BURST = 64,  // beats per request at most, >= 1
    parameter int unsigned MAX_OUT = 4,  // outstanding requests at most, >= 1
    localparam int unsigned BEATS_W = $clog2(MAX_BURST + 1)  // bits of a request length
) (
    input logic clk,
    input logic rst_n,

    input  logic              cmd_valid,
    output logic              cmd_ready,
    input  logic [ADDR_W-1:0] cmd_addr,
    input  logic [ LEN_W-1:0] cmd_beats,

    output logic               req_valid,
    input  logic               req_ready,
    output logic [ ADDR_W-1:0] req_addr,
    output logic [BEATS_W-1:0] req_beats,

    input  logic cpl,
    output logic idle
);

  localparam int unsigned BEAT_LOG = $clog2(BEAT_BYTES);  // byte-in-beat address bits
  localparam int unsigned PAGE_LOG = $clog2(PAGE_BYTES);  // byte-in-page address bits
  localparam int unsigned PAGE_BEATS = PAGE_BYTES / BEAT_BYTES;  // beats per page
  localparam int unsigned IN_PAGE_W = PAGE_LOG - BEAT_LOG;  // beat-in-page index bits
  localparam int unsigned OUT_W = $clog2(MAX_OUT + 1);  // bits of the outstanding count
  // compare width: a LEN_W narrower than a page's beat count must not truncate the limits
  localparam int unsigned CMP_W = (LEN_W > IN_PAGE_W + 1) ? LEN_W : IN_PAGE_W + 1;
  localparam int unsigned BURST_W = (CMP_W > BEATS_W) ? CMP_W : BEATS_W;  // and MAX_BURST

  logic [ADDR_W-1:0] addr_q, addr_d;  // address of the next request
  logic [LEN_W-1:0] rem_q, rem_d;  // beats not yet requested
  logic [OUT_W-1:0] out_q, out_d;  // requests issued and not completed
  logic [IN_PAGE_W:0] to_page;  // beats from addr_q to the end of its page
  logic [  LEN_W-1:0] n;  // beats of the next request
  logic cutting, req_fire;

  always_comb begin
    to_page = (IN_PAGE_W + 1)'(PAGE_BEATS) - {1'b0, addr_q[BEAT_LOG+:IN_PAGE_W]};
    n = rem_q;
    if (BURST_W'(n) > BURST_W'(MAX_BURST)) n = LEN_W'(MAX_BURST);
    if (CMP_W'(n) > CMP_W'(to_page)) n = LEN_W'(to_page);
  end

  assign cutting   = (rem_q != '0);
  assign cmd_ready = !cutting;
  // valid from registers only: never from req_ready
  assign req_valid = cutting && (out_q < OUT_W'(MAX_OUT));
  assign req_addr  = addr_q;
  assign req_beats = BEATS_W'(n);
  assign req_fire  = req_valid && req_ready;
  assign idle      = !cutting && (out_q == '0);

  always_comb begin
    addr_d = addr_q;
    rem_d  = rem_q;
    out_d  = out_q + OUT_W'(req_fire) - OUT_W'(cpl);
    if (cmd_valid && cmd_ready) begin
      addr_d = cmd_addr;
      rem_d  = cmd_beats;
    end else if (req_fire) begin
      addr_d = addr_q + (ADDR_W'(n) << BEAT_LOG);
      rem_d  = rem_q - n;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      addr_q <= '0;
      rem_q  <= '0;
      out_q  <= '0;
    end else begin
      addr_q <= addr_d;
      rem_q  <= rem_d;
      out_q  <= out_d;
    end
  end

  if (MAX_BURST < 1 || MAX_OUT < 1 || PAGE_BYTES < 2 * BEAT_BYTES) begin : gen_check
    $error("asp_burst_cut: MAX_BURST, MAX_OUT >= 1 and PAGE_BYTES >= 2 * BEAT_BYTES");
  end

endmodule
