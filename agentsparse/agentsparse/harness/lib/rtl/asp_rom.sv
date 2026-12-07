// Module:     asp_rom
// Function:   Read-only table of 2**AW words of DW bits with a registered read; the
//             contents come in as the parameter INIT (word k in bits [k*DW +: DW]),
//             written by the study's Python into its generated header, so no `initial`
//             block or $readmemh is needed and every flow sees the same constant.
// Golden:     model/asp_rom.py::rom_read
// Latency:    1 cycle (rd_addr in cycle t -> rd_data in cycle t+1)
// Interfaces: read port [memory]: rd_addr -> rd_data (no handshake, every cycle)
// Parameters: none (module parameters AW, DW, INIT, set by each instance)
//
// Vivado maps a small constant table to LUTs and a large one to block RAM; yosys and the
// ASAP7 flow build logic from the constant (no macro). model/asp_rom.py::init_literal
// writes INIT for a generated header.

module asp_rom #(
    parameter int unsigned AW = 4,  // address bits: 2**AW words
    parameter int unsigned DW = 8,  // data bits per word
    parameter logic [(2**AW)*DW-1:0] INIT = '0  // contents, word k in [k*DW +: DW]
) (
    input  logic          clk,
    input  logic [AW-1:0] rd_addr,
    output logic [DW-1:0] rd_data
);

  logic [DW-1:0] data_d, data_q;  // the addressed word, registered

  assign data_d = INIT[rd_addr*DW+:DW];

  always_ff @(posedge clk) data_q <= data_d;

  assign rd_data = data_q;

  if (AW < 1 || DW < 1) begin : gen_check
    $error("asp_rom: AW and DW must be >= 1");
  end

endmodule
