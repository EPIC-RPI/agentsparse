// Module:     l4_runctl
// Function:   Run bookkeeping (CHOSEN IN U1, U4): at a run's start keeps its declared row
//             count; counts the rows as they end; says when the row in progress is the
//             run's last by count, and when the run declares no row at all.
// Golden:     model/l4.py::runctl
// Latency:    1 cycle from run_start or row_done to the outputs
// Interfaces: config [static]: cfg_rows, cfg_rows_en (read at run_start);
//             events [pulse]: run_start, row_done;
//             run [level]: count_on, last_row, empty
// Parameters: ROWS_W

`include "params.svh"

module l4_runctl #(
    parameter int unsigned ROWS_W = `ROWS_W  // row count bits
) (
    input logic clk,
    input logic rst_n,

    input logic [ROWS_W-1:0] cfg_rows,
    input logic              cfg_rows_en,

    input logic run_start,
    input logic row_done,

    output logic count_on,
    output logic last_row,
    output logic empty
);

  logic [ROWS_W-1:0] rows_q, done_q, done_nx;  // declared rows; rows ended so far
  logic en_q, empty_q, empty_d;

  assign done_nx  = done_q + ROWS_W'(1);
  assign empty_d  = cfg_rows_en && (cfg_rows == '0);  // registered: it gates w_ready
  assign count_on = en_q;
  assign last_row = en_q && (done_nx == rows_q);
  assign empty    = empty_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      en_q    <= 1'b0;
      empty_q <= 1'b0;
    end else if (run_start) begin
      en_q    <= cfg_rows_en;
      empty_q <= empty_d;
    end
  end

  always_ff @(posedge clk) begin
    if (run_start) begin
      rows_q <= cfg_rows;
      done_q <= '0;
    end else if (row_done) begin
      done_q <= done_nx;
    end
  end

endmodule : l4_runctl
