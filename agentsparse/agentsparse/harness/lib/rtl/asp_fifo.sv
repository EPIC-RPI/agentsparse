// Module:     asp_fifo
// Function:   Synchronous first-word-fall-through FIFO. The oldest entry is visible on
//             pop_data whenever pop_valid is high; count is the registered occupancy.
// Golden:     model/asp_fifo.py::fifo_trace
// Latency:    1 cycle (a word pushed in cycle t is poppable in cycle t+1)
// Interfaces: push [stream]: push_valid, push_ready, push_data;
//             pop [stream]: pop_valid, pop_ready, pop_data (first word visible);
//             count [level]: count (registered occupancy, excludes the current cycle's
//               push and pop)
// Parameters: none (module parameters WIDTH and DEPTH, set by each instance)
//
// Storage is a plain array read combinationally at the read pointer: on FPGA it maps to
// distributed RAM, in the ASAP7 flow to flops and a read mux. No reset on the array.

module asp_fifo #(
    parameter int unsigned WIDTH = 32,  // payload bits
    parameter int unsigned DEPTH = 4    // entries, a power of two
) (
    input logic clk,
    input logic rst_n,

    input  logic             push_valid,
    output logic             push_ready,
    input  logic [WIDTH-1:0] push_data,

    output logic             pop_valid,
    input  logic             pop_ready,
    output logic [WIDTH-1:0] pop_data,

    output logic [$clog2(DEPTH+1)-1:0] count
);

  localparam int unsigned PTR_W = $clog2(DEPTH);  // read/write pointer bits
  localparam int unsigned CNT_W = $clog2(DEPTH + 1);  // occupancy bits (0..DEPTH)

  if ((DEPTH & (DEPTH - 1)) != 0 || DEPTH < 2) begin : gen_check_depth
    $error("asp_fifo: DEPTH must be a power of two >= 2");
  end

  logic [WIDTH-1:0] mem_q[DEPTH];
  logic [PTR_W-1:0] wr_ptr_q, wr_ptr_d;
  logic [PTR_W-1:0] rd_ptr_q, rd_ptr_d;
  logic [CNT_W-1:0] count_q, count_d;
  logic do_push, do_pop;

  assign push_ready = (count_q != CNT_W'(DEPTH));
  assign pop_valid  = (count_q != '0);
  assign pop_data   = mem_q[rd_ptr_q];
  assign count      = count_q;

  assign do_push    = push_valid && push_ready;
  assign do_pop     = pop_valid && pop_ready;

  always_comb begin
    wr_ptr_d = do_push ? wr_ptr_q + PTR_W'(1) : wr_ptr_q;
    rd_ptr_d = do_pop ? rd_ptr_q + PTR_W'(1) : rd_ptr_q;
    count_d  = count_q + CNT_W'(do_push) - CNT_W'(do_pop);
  end

  always_ff @(posedge clk) begin
    if (do_push) mem_q[wr_ptr_q] <= push_data;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      wr_ptr_q <= '0;
      rd_ptr_q <= '0;
      count_q  <= '0;
    end else begin
      wr_ptr_q <= wr_ptr_d;
      rd_ptr_q <= rd_ptr_d;
      count_q  <= count_d;
    end
  end

endmodule : asp_fifo
