// Module:     asp_ram_sdp
// Function:   Simple dual-port RAM: one write port, one synchronous read port. The word at
//             rd_addr appears on rd_data one cycle later; a read of the address being
//             written in the same cycle returns the old word.
// Golden:     model/asp_ram_sdp.py::ram_trace
// Latency:    1 cycle (rd_addr in cycle t -> rd_data in cycle t+1)
// Interfaces: write port [memory]: wr_en, wr_addr, wr_data (no handshake: a write happens
//               when wr_en is high);
//             read port [memory]: rd_addr -> rd_data (no handshake, every cycle)
// Parameters: none (module parameters AW and DW, set by each instance)
//
// Written in the shape both flows recognise: Vivado infers block RAM (or distributed RAM
// for small sizes), the ASAP7 flow maps the array to flops. No reset on the array or on
// the output register, so the inference is never blocked.

module asp_ram_sdp #(
    parameter int unsigned AW = 10,  // address bits: 2**AW words
    parameter int unsigned DW = 32   // data bits per word
) (
    input logic clk,

    input logic          wr_en,
    input logic [AW-1:0] wr_addr,
    input logic [DW-1:0] wr_data,

    input  logic [AW-1:0] rd_addr,
    output logic [DW-1:0] rd_data
);

  localparam int unsigned WORDS = 2 ** AW;  // number of words

  logic [DW-1:0] mem_q[WORDS];
  logic [DW-1:0] rd_data_q, rd_data_d;

  assign rd_data = rd_data_q;

  always_ff @(posedge clk) begin
    if (wr_en) mem_q[wr_addr] <= wr_data;
  end

  assign rd_data_d = mem_q[rd_addr];

  always_ff @(posedge clk) begin
    rd_data_q <= rd_data_d;
  end

endmodule : asp_ram_sdp
