// Module:     l4_cmerge
// Function:   Merges one run's NP lane frames into row order (port k's i-th row is row
//             k + i NP): round robin over the ports, a port that has given its last word
//             skipped; marks the run's final word; at the run's start decides from its
//             descriptor and the NP first words whether the run is a stub.
// Golden:     model/l4c.py::cmerge
// Latency:    0 (combinational) from a lane word to m_valid; one word per cycle; a run
//             starts when its descriptor and every port's first word are there
// Interfaces: run [stream]: r_valid, r_ready, r_void, r_code (the decoder's: the VOID
//               flag, and 0 or the status it refused the run with);
//             lanes [stream x NP]: l_valid, l_ready, l_data, l_last (port k at bit k of
//               l_valid, l_ready, l_last and at [k*OUT_W +: OUT_W] of l_data);
//             merged [stream]: m_valid, m_ready, m_data, m_fin, m_stub, m_void, m_code
//               (m_stub, m_void, m_code: the run's, held from its start)
// Parameters: NP, NP_W, OUT_W, ST_W

`include "params.svh"

module l4_cmerge #(
    parameter int unsigned NP    = `NP,     // lane groups
    parameter int unsigned NP_W  = `NP_W,   // a port index
    parameter int unsigned OUT_W = `OUT_W,  // lane word bits (S11a)
    parameter int unsigned ST_W  = `ST_W    // status bits
) (
    input logic clk,
    input logic rst_n,

    input  logic            r_valid,
    output logic            r_ready,
    input  logic            r_void,
    input  logic [ST_W-1:0] r_code,

    input  logic [   NP-1:0] l_valid,
    output logic [   NP-1:0] l_ready,
    input  logic [NP*OUT_W-1:0] l_data,
    input  logic [   NP-1:0] l_last,

    output logic             m_valid,
    input  logic             m_ready,
    output logic [OUT_W-1:0] m_data,
    output logic             m_fin,
    output logic             m_stub,
    output logic             m_void,
    output logic [ ST_W-1:0] m_code
);

  // the lane word (decode-kernel contract 3.2, S11a)
  localparam int unsigned HDR_BIT = 98;  // [98] hdr_err
  localparam int unsigned X_BIT = 100;  // [100] x_err

  logic void_q;
  logic [ST_W-1:0] code_q;
  logic run_q, stub_q, start, take, skip, adv, fin_now, stub_d, run_end;
  logic [NP_W-1:0] ptr_q, ptr_nx;
  logic [NP-1:0] ended_q, ended_d, ended_nx, bad, sel_hot;
  logic sel_valid, sel_last;

  // a port's first word says its input was a stub: x_err, or a one-word weight frame
  for (genvar k = 0; k < NP; k++) begin : g_head
    assign bad[k] = l_data[k*OUT_W+X_BIT] || (l_last[k] && l_data[k*OUT_W+HDR_BIT]);
    assign sel_hot[k] = ptr_q == NP_W'(k);
  end

  assign start = !run_q && r_valid && (&l_valid);
  assign r_ready = start;
  assign stub_d = r_void || (r_code != '0) || (|bad);

  assign sel_valid = |(l_valid & sel_hot);
  assign sel_last = |(l_last & sel_hot);
  assign m_data = l_data[ptr_q*OUT_W+:OUT_W];
  assign m_valid = run_q && sel_valid && !(|(ended_q & sel_hot));
  assign take = m_valid && m_ready;
  assign skip = run_q && (|(ended_q & sel_hot));  // an ended port: move on
  assign l_ready = {NP{run_q && m_ready && !skip}} & sel_hot;
  assign ended_nx = ended_q | (sel_hot & {NP{take && sel_last}});
  assign fin_now = &ended_nx;
  assign m_fin = &(ended_q | (sel_hot &{NP{sel_last}}));
  assign m_stub = stub_q;
  assign m_void = void_q;
  assign m_code = code_q;
  assign adv = take || skip;
  assign run_end = take && fin_now;
  assign ptr_nx = (fin_now || (ptr_q == NP_W'(NP - 1))) ? '0 : ptr_q + NP_W'(1);
  assign ended_d = fin_now ? '0 : ended_nx;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q   <= 1'b0;
      ptr_q   <= '0;
      ended_q <= '0;
    end else begin
      if (start) run_q <= 1'b1;
      else if (run_end) run_q <= 1'b0;
      if (adv) ptr_q <= ptr_nx;
      if (adv) ended_q <= ended_d;
    end
  end

  always_ff @(posedge clk) begin
    if (start) begin
      stub_q <= stub_d;
      void_q <= r_void;
      code_q <= r_code;
    end
  end

endmodule : l4_cmerge
