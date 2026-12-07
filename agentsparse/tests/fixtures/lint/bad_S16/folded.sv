// Module:     folded
// Function:   A three-stage pipeline (an xor, then an add) written as one block, beside
//             a tick toggle, a token counter and a running maximum of the inputs, all of
//             it in one always_comb over packed structs, which is what the advisory looks
//             for: the pipeline and the three pieces of bookkeeping are four jobs, and each
//             would read better as its own named sub-unit with its own header, golden
//             function and testbench, wired together by a parent that does nothing else.
// Golden:     model/demo.py::folded
// Latency:    3 cycles from a_valid to y_valid
// Interfaces: a [stream]: a_valid, a_ready, a_data;
//             y [stream]: y_valid, y_ready, y_data;
//             side [level]: tick, par, cnt, top
// Parameters: none
module folded #(
    parameter int unsigned W = 8,  // data width
    parameter logic [W-1:0] MASK = '1,  // what stage one xors in
    parameter logic [W-1:0] STEP = '1  // what stage two adds
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         a_valid,
    output logic         a_ready,
    input  logic [W-1:0] a_data,
    output logic         y_valid,
    input  logic         y_ready,
    output logic [W-1:0] y_data,
    input  logic         tick,
    output logic         par,
    output logic [W-1:0] cnt,
    output logic [W-1:0] top
);
  typedef struct packed {
    logic v;  // a token is here
    logic [W-1:0] d;  // its value
  } st_t;
  typedef struct packed {
    logic par;  // toggles on every tick
    logic [W-1:0] cnt;  // counts accepted tokens
    logic [W-1:0] top;  // the largest value seen
  } sm_t;
  st_t s1_q, s1_d, s2_q, s2_d, s3_q, s3_d;
  sm_t sm_q, sm_d;
  logic e1, e2, e3, take;
  assign e3 = !s3_q.v || y_ready;
  assign e2 = !s2_q.v || e3;
  assign e1 = !s1_q.v || e2;
  assign a_ready = e1;
  assign take = a_valid && a_ready;
  always_comb begin
    sm_d = sm_q;
    s1_d = s1_q;
    s2_d = s2_q;
    s3_d = s3_q;
    if (tick) sm_d.par = !sm_q.par;
    if (take) sm_d.cnt = sm_q.cnt + W'(1);
    if (take && a_data > sm_q.top) sm_d.top = a_data;
    if (e1) s1_d = '{v: take, d: a_data};
    if (e2) s2_d = '{v: s1_q.v, d: s1_q.d ^ MASK};
    if (e3) s3_d = '{v: s2_q.v, d: s2_q.d + STEP};
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sm_q <= '0;
      s1_q <= '0;
      s2_q <= '0;
      s3_q <= '0;
    end else begin
      sm_q <= sm_d;
      s1_q <= s1_d;
      s2_q <= s2_d;
      s3_q <= s3_d;
    end
  end
  assign y_valid = s3_q.v;
  assign y_data = s3_q.d;
  assign {par, cnt, top} = {sm_q.par, sm_q.cnt, sm_q.top};
endmodule
