// Properties: asp_rom (asp prove --library asp_rom; live assertions in every simulation
//             that instantiates it).
// prove:      AW=3 DW=5 INIT=40'hA5C3F09617
// prove:      AW=6 DW=17 INIT=1088'h40b2a0b39087485ab438fa2261142a8b96468da3a91206491c449ad253d52d2898384cf026e353a7e9ef55058289c1486aa5ff53e72a68556f4ad58579dac4916624b5055b7f2e3f175febd095f8c304b1868ec56763c6b26e997d8ce256831b4aa1a9e6d7456cceb6ff1bcc2e0cd71a0396e5d072eac176a7bbf95e502f5257be8bea11fa7d0000
//
// rd_data is the word INIT holds at the address of the cycle before (the registered
// read). Word widths that are not a power of two make INIT[rd_addr*DW +: DW] a select
// yosys can index past the vector (an x fill): the proof reads it as asp prove does every
// such select, and must still prove (the second point is the exponent table of a study).
// Covers: the first and the last word are read.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_rom_props #(
    parameter int unsigned AW = 4,  // address bits
    parameter int unsigned DW = 8,  // data bits per word
    parameter logic [(2**AW)*DW-1:0] INIT = '0  // contents, word k in [k*DW +: DW]
) (
    input logic          clk,
    input logic [AW-1:0] rd_addr,
    input logic [DW-1:0] rd_data
);

  // two edges have passed (seen_q after the first, armed_q after the second): checked
  // from the third. A simulation whose random start leaves clk at 0 has an edge at
  // time 0 that not every process sees (spa_dot at ASP_SEED=2, 2026-11-23: this
  // checker counted it, the flop it watches did not), so the first edge is not
  // trusted; a proof loses nothing but one cycle.
  logic seen_q = 1'b0;
  logic armed_q = 1'b0;
  logic [AW-1:0] addr_q = '0;  // the address of the cycle before

  always_ff @(posedge clk) begin
    seen_q <= 1'b1;
    armed_q <= seen_q;
    addr_q <= rd_addr;
  end

  always @(posedge clk) begin  // sampled at the edge, as the module samples rd_addr
    if (armed_q) begin
      a_read : assert (rd_data == INIT[addr_q*DW+:DW]);
      c_first : cover (addr_q == '0);
      c_last : cover (addr_q == '1);
    end
  end

endmodule

bind asp_rom asp_rom_props #(.AW(AW), .DW(DW), .INIT(INIT)) u_props (.*);
/* verilator lint_on PROCASSINIT */
