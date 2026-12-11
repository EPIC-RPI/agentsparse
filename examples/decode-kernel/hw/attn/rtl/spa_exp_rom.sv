// Module:     spa_exp_rom
// Function:   The exponent table of spa_smax: word rd_addr of the generated table
//             (hw/rtl/gen/exp_rom.svh, spa_core.exp_lut), registered. The library's asp_rom
//             reads its INIT with a variable part-select, which asp prove cannot read (yosys
//             x-fills it); here the word is picked by a constant compare per entry.
// Golden:     model/op_spa.py::exp_entry
// Latency:    1 cycle (rd_addr in cycle t -> rd_data in cycle t+1)
// Interfaces: read port [memory]: rd_addr, rd_data
// Parameters: EXP_W, EXP_F
`include "params.svh"
`include "exp_rom.svh"

module spa_exp_rom #(
    parameter int unsigned AW = `EXP_F,  // address bits: 2^EXP_F entries
    parameter int unsigned DW = `EXP_W + 1  // bits of an entry
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic [AW-1:0] rd_addr,
    output logic [DW-1:0] rd_data
);

  localparam logic [(1<<AW)*DW-1:0] TABLE = `SPA_EXP_LUT;  // entry k in [k*DW +: DW]

  logic [DW-1:0] data_d, data_q;

  always_comb begin
    data_d = '0;
    for (int unsigned k = 0; k < (1 << AW); k++) begin
      if (rd_addr == AW'(k)) data_d = TABLE[k*DW+:DW];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) data_q <= '0;
    else data_q <= data_d;
  end

  assign rd_data = data_q;

endmodule : spa_exp_rom
