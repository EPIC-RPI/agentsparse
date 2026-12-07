// Module:     mc_hits
// Function:   One bit per queue entry: its row is the open row of its bank. Kept up to
//             date incrementally instead of recomputed every cycle: set on allocation
//             from the bank's state, then changed only by the commands to its bank (an
//             ACT sets the entries of the opened row, a PRE or PREA clears the bank's).
// Golden:     model/hits.py::hits_trace
// Latency:    1 cycle (a command or an allocation in cycle t shows from cycle t+1)
// Interfaces: alloc/alloc_idx/alloc_bank/alloc_row (allocation); bank_open, bank_row
//             (bank state now); act_fire/pre_fire/prea_fire with cmd_bank, cmd_row
//             (commands issued now); e_bank, e_row (the entries); no handshake ->
//             hit_vec (levels)
// Parameters: QUEUE_DEPTH, QA_W, NB, BANK_W, ROW_W
//
// A full compare of every entry against its bank's open row each cycle (the single-cycle
// scheduler did that) sits on the scheduler's critical path. Here the compare is against
// the one row a command opens, and it lands a cycle later: harmless, because a RD can
// follow its ACT only RCD cycles later.
`include "mc_params.svh"

module mc_hits (
    input logic clk,
    input logic rst_n,

    input logic                  alloc,
    input logic [  `MC_QA_W-1:0] alloc_idx,
    input logic [`MC_BANK_W-1:0] alloc_bank,
    input logic [ `MC_ROW_W-1:0] alloc_row,

    input logic [    `MC_NB-1:0]                bank_open,
    input logic [    `MC_NB-1:0][`MC_ROW_W-1:0] bank_row,
    input logic                                 act_fire,
    input logic                                 pre_fire,
    input logic                                 prea_fire,
    input logic [`MC_BANK_W-1:0]                cmd_bank,
    input logic [ `MC_ROW_W-1:0]                cmd_row,

    input  logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    input  logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row,
    output logic [`MC_QUEUE_DEPTH-1:0]                 hit_vec
);

  localparam int unsigned D = `MC_QUEUE_DEPTH;  // entries

  logic [D-1:0] hit_q, hit_d;
  logic new_hit;  // the allocated entry's row is open, counting this cycle's command

  always_comb begin
    new_hit = bank_open[alloc_bank] && (bank_row[alloc_bank] == alloc_row);
    if (act_fire && cmd_bank == alloc_bank) new_hit = (cmd_row == alloc_row);
    if (prea_fire || (pre_fire && cmd_bank == alloc_bank)) new_hit = 1'b0;
    hit_d = hit_q;
    for (int e = 0; e < D; e++) begin
      if (act_fire && e_bank[e] == cmd_bank) hit_d[e] = (e_row[e] == cmd_row);
      if (prea_fire || (pre_fire && e_bank[e] == cmd_bank)) hit_d[e] = 1'b0;
    end
    if (alloc) hit_d[alloc_idx] = new_hit;
  end

  assign hit_vec = hit_q;

  always_ff @(posedge clk) begin
    if (!rst_n) hit_q <= '0;
    else hit_q <= hit_d;
  end

endmodule : mc_hits
