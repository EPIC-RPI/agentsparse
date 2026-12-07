// Module:     mp_zip_issue
// Function:   Request side of mp_zip2: one sequential stream per region (stream s reads
//             cfg_len beats from cfg_base + s * stride pages, on tag s), maximum-length
//             requests cut at page ends, streams taken in turn; a stream issues only while
//             its beats in flight or buffered plus the request fit its credit limit.
// Golden:     model/zip2.py::issue
// Latency:    first request 3 cycles after start (stream state, request length, request
//             register); then up to one request per cycle, one per stream every 2 cycles
// Interfaces: start [pulse]: start;
//             config [static]: cfg_base, cfg_len, log2s, credit, stride (stable from start to
//               done);
//             pop [pulse]: pop (stream s's FIFO released one beat this cycle);
//             req [stream]: req_* (requests out, tag = stream)
// Parameters: ADDR_W, LEN_W, BEATS_W, TAG_W, BEAT_BYTES, MAX_BURST, PAGE_BEATS,
//             PAGE_BYTES, ZIP_FIFO_DEPTH, ZIP_LOG2S_W, ZIP_CREDIT_W, ZIP_STRIDE_W
`include "mp_params.svh"

module mp_zip_issue #(
    parameter int unsigned S = 4  // streams this instance can run (a power of two)
) (
    input logic clk,
    input logic rst_n,

    input logic                        start,
    input logic [      `MP_ADDR_W-1:0] cfg_base,
    input logic [       `MP_LEN_W-1:0] cfg_len,
    input logic [ `MP_ZIP_LOG2S_W-1:0] log2s,
    input logic [`MP_ZIP_CREDIT_W-1:0] credit,
    input logic [`MP_ZIP_STRIDE_W-1:0] stride,
    input logic [               S-1:0] pop,

    output logic                   req_valid,
    input  logic                   req_ready,
    output logic [ `MP_ADDR_W-1:0] req_addr,
    output logic [`MP_BEATS_W-1:0] req_beats,
    output logic [  `MP_TAG_W-1:0] req_tag
);

  localparam int unsigned SIDX_W = $clog2(S);  // stream index bits
  localparam int unsigned CR_W = $clog2(`MP_ZIP_FIFO_DEPTH + 1) + 1;  // beats in flight
  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat bits
  localparam int unsigned PAGE_BITS = $clog2(`MP_PAGE_BEATS);  // beat-in-page bits
  localparam int unsigned PAGE_SHIFT = $clog2(`MP_PAGE_BYTES);  // byte-in-page bits

  // Per-stream state, packed (stream s at index s) so one reset value clears it.
  logic [S-1:0][`MP_ADDR_W-1:0] addr_q, addr_d;  // stream s: next request address
  logic [S-1:0][`MP_LEN_W-1:0] left_q, left_d;  // beats not yet requested
  logic [S-1:0][CR_W-1:0] infl_q, infl_d;  // beats requested, not yet popped
  logic [SIDX_W-1:0] rr_q, rr_d;  // stream considered this cycle
  logic rv_q, rv_d;  // request register holds a request
  logic [`MP_ADDR_W-1:0] ra_q, ra_d;
  logic [`MP_BEATS_W-1:0] rb_q, rb_d;
  logic [SIDX_W-1:0] rt_q, rt_d;
  logic [SIDX_W-1:0] last_s;  // highest stream of the job
  logic [  CR_W-1:0] limit;  // credit limit in beats
  logic [S-1:0][`MP_BEATS_W-1:0] nb_q, nb_d;  // stream s: its next request's length
  logic [S-1:0] stale_q, stale_d;  // stream s changed last cycle: nb_q[s] not yet current
  logic [S-1:0][PAGE_BITS:0] page_left;
  logic [S-1:0][`MP_LEN_W-1:0] len;
  logic [`MP_BEATS_W-1:0] beats;
  logic can, load, req_fire;
  logic [`MP_ADDR_W-1:0] region;  // bytes between two streams' regions

  assign last_s = SIDX_W'(1 << log2s) - SIDX_W'(1);
  // Credit 0 = the FIFO; a limit below one maximum request could never issue it.
  always_comb begin
    limit = CR_W'(credit);
    if (credit == '0 || int'(credit) > `MP_ZIP_FIFO_DEPTH) limit = CR_W'(`MP_ZIP_FIFO_DEPTH);
    else if (int'(credit) < `MP_MAX_BURST) limit = CR_W'(`MP_MAX_BURST);
  end
  assign region = `MP_ADDR_W'(stride) << PAGE_SHIFT;

  // Each stream's next request length = min(MAX_BURST, left, page end), registered: a
  // stream that just issued waits one cycle for it (the others take their turn).
  always_comb begin
    for (int unsigned s = 0; s < S; s++) begin
      page_left[s] = (PAGE_BITS + 1)'(`MP_PAGE_BEATS) - {1'b0, addr_q[s][BB_BITS+:PAGE_BITS]};
      len[s] = `MP_LEN_W'(`MP_MAX_BURST);
      if (left_q[s] < len[s]) len[s] = left_q[s];
      if (`MP_LEN_W'(page_left[s]) < len[s]) len[s] = `MP_LEN_W'(page_left[s]);
      nb_d[s] = `MP_BEATS_W'(len[s]);
    end
  end

  assign beats = nb_q[rr_q];
  assign req_fire = rv_q && req_ready;
  assign can = !stale_q[rr_q] && (beats != '0) && (int'(infl_q[rr_q]) + int'(beats) <= int'(limit));
  assign load = can && (!rv_q || req_fire);
  assign req_valid = rv_q;
  assign req_addr = ra_q;
  assign req_beats = rb_q;
  assign req_tag = `MP_TAG_W'(rt_q);

  always_comb begin
    for (int unsigned s = 0; s < S; s++) begin
      addr_d[s]  = addr_q[s];
      left_d[s]  = left_q[s];
      infl_d[s]  = infl_q[s] - CR_W'(pop[s]);
      stale_d[s] = 1'b0;
      if (load && SIDX_W'(s) == rr_q) begin
        addr_d[s]  = addr_q[s] + (`MP_ADDR_W'(beats) << BB_BITS);
        left_d[s]  = left_q[s] - `MP_LEN_W'(beats);
        infl_d[s]  = infl_q[s] + CR_W'(beats) - CR_W'(pop[s]);
        stale_d[s] = 1'b1;
      end
      if (start) begin
        addr_d[s]  = cfg_base + `MP_ADDR_W'(s) * region;
        left_d[s]  = (SIDX_W'(s) <= last_s) ? cfg_len : '0;
        infl_d[s]  = '0;
        stale_d[s] = 1'b1;
      end
    end
    rv_d = load || (rv_q && !req_ready);
    ra_d = load ? addr_q[rr_q] : ra_q;
    rb_d = load ? beats : rb_q;
    rt_d = load ? rr_q : rt_q;
    rr_d = rr_q;
    if (load || !can) rr_d = (rr_q == last_s) ? '0 : rr_q + SIDX_W'(1);
    if (start) begin
      rv_d = 1'b0;
      rr_d = '0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      addr_q <= '0;
      left_q <= '0;
      infl_q <= '0;
      nb_q <= '0;
      stale_q <= '1;
      rr_q <= '0;
      rv_q <= 1'b0;
      ra_q <= '0;
      rb_q <= '0;
      rt_q <= '0;
    end else begin
      addr_q <= addr_d;
      left_q <= left_d;
      infl_q <= infl_d;
      nb_q <= nb_d;
      stale_q <= stale_d;
      rr_q <= rr_d;
      rv_q <= rv_d;
      ra_q <= ra_d;
      rb_q <= rb_d;
      rt_q <= rt_d;
    end
  end

endmodule : mp_zip_issue
